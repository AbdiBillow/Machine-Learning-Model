"""
Pipeline functions for the Somalia food price prediction app.

Everything here is plain Python (no Streamlit), so it can be tested on its own.
Steps: read file -> clean -> convert to USD -> split -> train/compare -> predict.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- settings
UNITS = ["KG", "L", "Head"]
UNIT_LABELS = {"KG": "kg", "L": "litre", "Head": "head"}
FEATURES = ["Admin 2", "Market Name", "Commodity", "Month", "Year", "Currency", "Unit"]
TEXT_FEATURES = ["Admin 2", "Market Name", "Commodity", "Currency", "Unit"]
NUMBER_FEATURES = ["Month", "Year"]
TARGET = "Price_USD"
START_DATE = "1995-01-15"
SERIES = ["Market Name", "Commodity", "Unit", "Currency"]   # one price series = one item in one market
SVR_MAX_ROWS = 8000   # SVR is slow on large data, so it uses the most recent rows only

# columns of the WFP/HDX file that we use (all other columns are dropped)
HDX_COLUMNS = {"date": "Date", "admin2": "Admin 2", "market": "Market Name", "commodity": "Commodity",
               "unit": "Unit", "currency": "Currency", "price": "Price", "priceflag": "Flag"}
# columns of the older WFP export
OLD_COLUMNS = {"Price Date": "Date", "Admin 2": "Admin 2", "Market Name": "Market Name",
               "Commodity": "Commodity", "Unit": "Unit", "Currency": "Currency", "Price": "Price",
               "Data Type": "Flag"}


# ---------------------------------------------------------------- 1. read
def read_price_file(file):
    """Read the CSV and return a table with the standard columns Date, Admin 2, Market Name,
    Commodity, Unit, Currency, Price, Flag. Accepts the new HDX file and the older WFP export."""
    table = pd.read_csv(file, low_memory=False)
    table.columns = [str(c).strip() for c in table.columns]
    lower = {c.lower(): c for c in table.columns}

    if set(HDX_COLUMNS).issubset(lower):                     # new HDX file
        table = table[[lower[c] for c in HDX_COLUMNS]].copy()
        table.columns = list(HDX_COLUMNS.values())
        table = table[~table["Date"].astype(str).str.startswith("#")]   # tag row of some downloads
        table["Date"] = pd.to_datetime(table["Date"], errors="coerce")
    elif set(OLD_COLUMNS).issubset(table.columns):           # older export
        table = table[list(OLD_COLUMNS)].rename(columns=OLD_COLUMNS)
        table["Date"] = pd.to_datetime(table["Date"], dayfirst=True, errors="coerce")
        is_real = table["Flag"].astype(str).str.strip().str.lower().eq("aggregated")
        table["Flag"] = np.where(is_real, "", "forecast")
    else:
        needed = ", ".join(HDX_COLUMNS)
        raise ValueError(f"The file does not look like a WFP price file. Expected the columns: {needed}.")
    return table


# ---------------------------------------------------------------- 2. clean
def clean_prices(raw, start_date=START_DATE):
    """Return (prices, rate_rows): price records in KG, L or Head, and the exchange-rate records."""
    data = raw.copy()
    for col in ["Admin 2", "Market Name", "Commodity", "Unit", "Currency", "Flag"]:
        data[col] = data[col].astype("string").str.strip()
        data[col] = data[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    data["Price"] = pd.to_numeric(data["Price"], errors="coerce")
    data = data.drop_duplicates()
    data = data[~data["Flag"].fillna("").str.contains("forecast", case=False)]
    data = data.drop(columns="Flag")

    is_rate = data["Commodity"].str.lower().eq("exchange rate").fillna(False)
    rate_rows = data[is_rate]
    prices = data[~is_rate].copy()

    prices["Unit"] = prices["Unit"].str.upper().replace({"HEAD": "Head"})
    prices["Currency"] = prices["Currency"].str.upper()
    prices = prices[prices["Unit"].isin(UNITS) & prices["Currency"].isin(["SOS", "SLS", "USD"])]
    prices = prices.dropna(subset=["Date", "Price", "Admin 2", "Market Name", "Commodity"])
    prices = prices[(prices["Price"] > 0) & (prices["Date"] >= start_date)].copy()
    if prices.empty:
        raise ValueError("No usable price records remain after cleaning.")

    prices["Month"] = prices["Date"].dt.month.astype(int)
    prices["Year"] = prices["Date"].dt.year.astype(int)
    prices["YM"] = prices["Date"].dt.to_period("M")
    for col in ["Admin 2", "Market Name", "Commodity", "Unit", "Currency"]:
        prices[col] = prices[col].astype(str)
    return prices.reset_index(drop=True), rate_rows


# ---------------------------------------------------------------- 3. USD
def convert_to_usd(prices, rate_rows, last_training_month, fallback=None):
    """Divide each local price by the exchange rate of the same month.
    Months without a valid rate are filled with the mean of the valid training-period rates.
    `fallback` gives rates ({'SOS': ..., 'SLS': ...}) used when the file has no rate records at all."""
    fallback = fallback or {"SOS": 26000.0, "SLS": 10000.0}
    all_months = pd.period_range(prices["YM"].min(), prices["YM"].max(), freq="M")
    rate_tables, filled, mean_rates = {}, {}, {}
    for currency in ["SOS", "SLS"]:
        rows = rate_rows[rate_rows["Currency"].astype(str).str.upper() == currency]
        monthly = rows.groupby(rows["Date"].dt.to_period("M"))["Price"].median().reindex(all_months)
        neighbours = monthly.rolling(5, center=True, min_periods=3).median()
        monthly[(monthly / neighbours - 1).abs() > 0.20] = np.nan          # remove odd rates
        mean_rate = monthly[:last_training_month].mean()
        if not np.isfinite(mean_rate):
            mean_rate = float(fallback[currency])
        filled[currency] = monthly.isna()
        mean_rates[currency] = float(mean_rate)
        rate_tables[currency] = monthly.fillna(mean_rate)

    out = prices.copy()
    out["USD Rate"] = 1.0
    for currency in ["SOS", "SLS"]:
        mask = out["Currency"] == currency
        out.loc[mask, "USD Rate"] = out.loc[mask, "YM"].map(rate_tables[currency]).values
    out[TARGET] = out["Price"] / out["USD Rate"]
    return out, rate_tables, filled, mean_rates


# ---------------------------------------------------------------- 4. split
def default_test_start(prices):
    """2025-01-01 if the data reaches 2025; otherwise the date after the first 80% of months."""
    if prices["Date"].max() >= pd.Timestamp("2025-01-01"):
        return pd.Timestamp("2025-01-01")
    dates = np.sort(prices["Date"].unique())
    return pd.Timestamp(dates[min(max(int(len(dates) * 0.8), 1), len(dates) - 1)])


def trim_extremes(table):
    """Remove the most extreme 1% at each end of every item (items with < 10 records are kept)."""
    group = table.groupby(["Commodity", "Unit"])[TARGET]
    low, high, size = group.transform("quantile", 0.01), group.transform("quantile", 0.99), group.transform("size")
    keep = (size < 10) | ((table[TARGET] >= low) & (table[TARGET] <= high))
    return table[keep]


def split_and_clean(prices, test_start):
    """Split by date and remove bad records using training data only."""
    train_all = prices[prices["Date"] < test_start]
    test_all = prices[prices["Date"] >= test_start]
    usual = train_all.groupby(["Commodity", "Unit"])[TARGET].median().rename("usual")

    def remove_mistakes(table):
        table = table.join(usual, on=["Commodity", "Unit"])
        bad = (table[TARGET] > 20 * table["usual"]) | (table[TARGET] < table["usual"] / 20)
        return table[~bad].drop(columns="usual"), table[bad]

    train_all, bad_train = remove_mistakes(train_all)
    test_all, bad_test = remove_mistakes(test_all)
    train = trim_extremes(train_all).reset_index(drop=True)
    return dict(train_all=train_all, test_all=test_all.reset_index(drop=True), train=train,
                bad_train=bad_train, bad_test=bad_test)


# ---------------------------------------------------------------- 5. models
def make_pipeline(model):
    text_steps = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                           ("encode", OneHotEncoder(handle_unknown="ignore"))])
    number_steps = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    prepare = ColumnTransformer([("text", text_steps, TEXT_FEATURES), ("numbers", number_steps, NUMBER_FEATURES)])
    return Pipeline([("prepare", prepare), ("model", model)])


def model_catalogue():
    return {"Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
            "XGBoost": XGBRegressor(random_state=42, n_jobs=-1),
            "SVR": SVR()}


START_SETTINGS = {"Linear Regression": {},
                  "Random Forest": {"n_estimators": 300, "min_samples_leaf": 2},
                  "XGBoost": {"n_estimators": 350, "learning_rate": 0.05, "max_depth": 6,
                              "subsample": 0.85, "colsample_bytree": 0.85},
                  "SVR": {"C": 20, "epsilon": 0.05, "gamma": "scale"}}

SETTINGS_TO_TRY = {"Linear Regression": {},
                   "Random Forest": {"n_estimators": [100, 200, 300], "min_samples_leaf": [1, 2, 4],
                                     "max_depth": [None, 12, 20], "max_features": ["sqrt", 0.5, 1.0]},
                   "XGBoost": {"n_estimators": [200, 350, 500], "learning_rate": [0.03, 0.05, 0.1],
                               "max_depth": [4, 6, 8], "subsample": [0.7, 0.85, 1.0],
                               "colsample_bytree": [0.7, 0.85, 1.0]},
                   "SVR": {"C": [1, 5, 20, 50], "epsilon": [0.01, 0.05, 0.1], "gamma": ["scale", 0.01, 0.05]}}


def cv_rounds(dates, folds=3, months=6):
    """Rolling cross-validation: every round trains on the past and checks the next `months` months."""
    month = dates.dt.to_period("M").reset_index(drop=True)
    last = month.max()
    rounds = []
    for k in range(folds - 1, -1, -1):
        check_end = last - k * months
        check_start = check_end - months + 1
        train_rows = np.where(month < check_start)[0]
        check_rows = np.where((month >= check_start) & (month <= check_end))[0]
        if len(train_rows) > 50 and len(check_rows) > 10:
            rounds.append((train_rows, check_rows))
    return rounds


def scores(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    nonzero = actual != 0
    return {"MAE": mean_absolute_error(actual, predicted),
            "RMSE": mean_squared_error(actual, predicted) ** 0.5,
            "R2": r2_score(actual, predicted) if len(actual) > 1 else float("nan"),
            "MAPE %": float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100)
            if nonzero.any() else float("nan")}


def add_rules(train_part, test_part):
    """Simple comparison rules: last known price / same month last year / average price."""
    out = test_part.copy()
    last = train_part.sort_values("Date").groupby(SERIES)[TARGET].last().rename("x")
    out["Last price"] = out.join(last, on=SERIES)["x"]
    last_year = train_part[train_part["Year"] == train_part["Year"].max()]
    same = last_year.groupby(SERIES + ["Month"])[TARGET].mean().rename("x")
    out["Same month last year"] = out.join(same, on=SERIES + ["Month"])["x"]
    out["Average price"] = out.join(train_part.groupby(SERIES)[TARGET].mean().rename("x"), on=SERIES)["x"]
    return out


RULE_TEXT = {"Rule: Last price": "Simple rule: assume the price stays as in the last known month.",
             "Rule: Same month last year": "Simple rule: assume the price equals the same month of the last training year.",
             "Rule: Average price": "Simple rule: assume the price equals the long-run average of that market and item."}


def explain_test_row(row, last_price_rmse):
    """Plain-language explanation of one row of the test table."""
    if row["Method"] in RULE_TEXT:
        return RULE_TEXT[row["Method"]]
    change = (row["RMSE"] / last_price_rmse - 1) * 100 if last_price_rmse else float("nan")
    if not np.isfinite(change):
        versus = "No last-price rule available for comparison"
    else:
        versus = f"{abs(change):.0f}% {'lower' if change < 0 else 'higher'} error than the last-price rule"
    if row["R2"] < 0:
        fit = "worse than simply guessing the average price"
    elif row["R2"] < 0.3:
        fit = "explains little of the price variation"
    elif row["R2"] < 0.7:
        fit = "explains part of the price variation"
    else:
        fit = "explains most of the price variation"
    return f"{versus[0].upper() + versus[1:]}; {fit}."


def explain_cv_row(row, best_cv):
    change = (row["CV RMSE tuned"] / row["CV RMSE start"] - 1) * 100
    if abs(change) < 1:
        text = "Tuning made little difference. "
    elif change < 0:
        text = f"Tuning cut the error by {-change:.0f}%. "
    else:
        text = "Tuning did not help. "
    return text + ("Lowest error in this unit, so it is chosen." if row["CV RMSE tuned"] == best_cv
                   else "Not the lowest error in this unit.")


def train_and_compare(split, tune=False, folds=3, tries=None, progress=None):
    """Train every model for every unit; choose the best by cross-validation; test on unseen months.
    Returns (cv_table, test_table, best_name_by_unit, predictions)."""
    tries = tries or {"Random Forest": 3, "XGBoost": 4, "SVR": 2}
    train, test = split["train"], split["test_all"]
    cv_rows, test_rows, predictions, best_settings = [], [], {}, {}
    work = [u for u in UNITS if (train["Unit"] == u).sum() >= 50 and (test["Unit"] == u).any()]
    total_steps, done = max(len(work) * 4, 1), 0

    for unit in work:
        train_u = train[train["Unit"] == unit].sort_values("Date").reset_index(drop=True)
        test_u = add_rules(train_u, test[test["Unit"] == unit])
        seen = test_u["Last price"].notna()
        for name, model in model_catalogue().items():
            if progress:
                progress(done / total_steps, f"{UNIT_LABELS[unit]}: {name}")
            fit_data = train_u.tail(SVR_MAX_ROWS) if name == "SVR" else train_u
            rounds = cv_rounds(fit_data["Date"], folds)
            fit_data = fit_data.reset_index(drop=True)

            start_pipe = make_pipeline(clone(model))
            start_pipe.set_params(**{"model__" + k: v for k, v in START_SETTINGS[name].items()})
            start_cv = (-cross_val_score(start_pipe, fit_data[FEATURES], fit_data[TARGET], cv=rounds,
                                         scoring="neg_root_mean_squared_error").mean() if rounds else float("nan"))

            grid = SETTINGS_TO_TRY[name]
            if tune and grid and rounds:
                n_iter = min(tries[name], int(np.prod([len(v) for v in grid.values()])))
                search = RandomizedSearchCV(make_pipeline(clone(model)), {"model__" + k: v for k, v in grid.items()},
                                            n_iter=n_iter, cv=rounds, scoring="neg_root_mean_squared_error",
                                            random_state=42)
                search.fit(fit_data[FEATURES], fit_data[TARGET])
                best, best_cv = search.best_estimator_, -search.best_score_
                best_settings[(unit, name)] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
            else:
                best = start_pipe.fit(fit_data[FEATURES], fit_data[TARGET])
                best_cv = start_cv
                best_settings[(unit, name)] = dict(START_SETTINGS[name])

            predicted = np.maximum(best.predict(test_u[FEATURES]), 0)
            predictions[(unit, name)] = predicted
            if seen.any():
                test_rows.append({"Unit": unit, "Method": name, "Rows": int(seen.sum()),
                                  **scores(test_u.loc[seen, TARGET], predicted[seen.values])})
            cv_rows.append({"Unit": unit, "Model": name, "CV RMSE start": start_cv, "CV RMSE tuned": best_cv,
                            "Settings": best_settings[(unit, name)]})
            done += 1

        for rule in ["Last price", "Same month last year", "Average price"]:
            ok = test_u[rule].notna()
            if ok.any():
                test_rows.append({"Unit": unit, "Method": "Rule: " + rule, "Rows": int(ok.sum()),
                                  **scores(test_u.loc[ok, TARGET], test_u.loc[ok, rule])})
        predictions[(unit, "test table")] = test_u

    if not cv_rows:
        raise ValueError("No unit has enough training and test records. Check the test-period setting.")
    cv_table = pd.DataFrame(cv_rows)
    cv_table["CV RMSE rank value"] = cv_table["CV RMSE tuned"].fillna(np.inf)
    best_by_unit = cv_table.loc[cv_table.groupby("Unit")["CV RMSE rank value"].idxmin()].set_index("Unit")["Model"].to_dict()
    cv_table = cv_table.drop(columns="CV RMSE rank value")
    test_table = pd.DataFrame(test_rows)

    explained = []
    for unit, table in test_table.groupby("Unit", sort=False):
        table = table.sort_values("RMSE").reset_index(drop=True)
        last = table.loc[table["Method"] == "Rule: Last price", "RMSE"]
        last_rmse = float(last.iloc[0]) if len(last) else float("nan")
        table["Explanation"] = table.apply(lambda r: explain_test_row(r, last_rmse), axis=1)
        explained.append(table)
    test_table = pd.concat(explained, ignore_index=True)
    best_cv_by_unit = cv_table.groupby("Unit")["CV RMSE tuned"].min()
    cv_table["Explanation"] = cv_table.apply(lambda r: explain_cv_row(r, best_cv_by_unit[r["Unit"]]), axis=1)
    return cv_table, test_table, best_by_unit, best_settings, predictions


def final_models(split, best_by_unit, best_settings, test_table):
    """Retrain the best model of every unit on ALL data (training + test months)."""
    everything = trim_extremes(pd.concat([split["train_all"], split["test_all"]], ignore_index=True))
    models, info = {}, {}
    for unit, name in best_by_unit.items():
        rows = everything[everything["Unit"] == unit]
        if name == "SVR" and len(rows) > SVR_MAX_ROWS:
            rows = rows.sort_values("Date").tail(SVR_MAX_ROWS)
        model = make_pipeline(clone(model_catalogue()[name]))
        model.set_params(**{"model__" + k: v for k, v in best_settings[(unit, name)].items()})
        models[unit] = model.fit(rows[FEATURES], rows[TARGET])
        mae = test_table[(test_table["Unit"] == unit) & (test_table["Method"] == name)]["MAE"]
        info[unit] = {"model": name, "test_mae": float(mae.iloc[0]) if len(mae) else float("nan"), "rows": len(rows)}
    items = everything[["Admin 2", "Market Name", "Commodity", "Unit", "Currency"]].drop_duplicates()
    return models, info, items, everything


def predict_price(models, items, town, market, commodity, month, year):
    """Return (price in USD, unit) for one market, commodity, month and year."""
    found = items[(items["Admin 2"] == town) & (items["Market Name"] == market) & (items["Commodity"] == commodity)]
    if found.empty:
        raise ValueError("This market and commodity combination is not in the data.")
    item = found.iloc[0]
    row = pd.DataFrame([{"Admin 2": town, "Market Name": market, "Commodity": commodity, "Month": int(month),
                         "Year": int(year), "Currency": item["Currency"], "Unit": item["Unit"]}])
    return max(float(models[item["Unit"]].predict(row[FEATURES])[0]), 0.0), item["Unit"]
