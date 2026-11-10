"""
Somalia Food Price Prediction
Thesis: Food Price Prediction Using Machine Learning in Somalia (SIMAD University, 2026)

Predicts retail prices (USD) from the WFP Somalia price file with Linear Regression,
Random Forest, XGBoost and SVR, separately for each unit (KG, L, Head).

Usage:
    python food_price_prediction.py path/to/wfp_food_prices_som.csv
Charts and result tables are saved in the current folder.
Set QUICK_TEST=1 in the environment for a fast trial run.
"""

# ======================================================================
# Step 1a — Load the tools
# ======================================================================
import os, sys, json, joblib, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')            # draw charts to files (no window needed)
import matplotlib.pyplot as plt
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

warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})


# ======================================================================
# Step 1b — Settings (change these values to change how the script behaves)
# ======================================================================
QUICK_TEST   = os.environ.get('QUICK_TEST') == '1'   # 1 = very short run to check everything works
START_DATE   = '1995-01-15'   # first date used (start of the WFP file)
TEST_START   = '2025-01-01'   # months from here on are the unseen test period
UNITS        = ['KG', 'L', 'Head']
CV_FOLDS     = 4              # number of cross-validation rounds
CV_MONTHS    = 6              # months in each validation block
SEARCH_TRIES = {'Random Forest': 6, 'XGBoost': 8, 'SVR': 4}   # settings tried per model

if QUICK_TEST:
    SEARCH_TRIES = {'Random Forest': 2, 'XGBoost': 2, 'SVR': 2}
    CV_FOLDS = 3

# The input columns (features) and the value we predict (target)
FEATURES = ['Admin 2', 'Market Name', 'Commodity', 'Month', 'Year', 'Currency', 'Unit']
TEXT_FEATURES = ['Admin 2', 'Market Name', 'Commodity', 'Currency', 'Unit']
NUMBER_FEATURES = ['Month', 'Year']
TARGET = 'Price_USD'


# ======================================================================
# Step 2 — Load the data (only the columns we use; all others are dropped)
# ======================================================================
csv_name = sys.argv[1] if len(sys.argv) > 1 else 'wfp_food_prices_som.csv'
columns_we_use = {'date': 'Date', 'admin2': 'Admin 2', 'market': 'Market Name', 'commodity': 'Commodity',
                  'unit': 'Unit', 'currency': 'Currency', 'price': 'Price', 'priceflag': 'Flag'}
raw = pd.read_csv(csv_name, usecols=list(columns_we_use)).rename(columns=columns_we_use)
raw = raw[~raw['Date'].astype(str).str.startswith('#')]     # remove the tag row some downloads contain
print('Rows in file:', len(raw))


# ======================================================================
# Step 3 — Clean the data
# Remove duplicates, forecast rows, missing or zero prices; keep only KG, litre or head.
# Exchange-rate rows are set aside for Step 4.
# ======================================================================
data = raw.drop_duplicates().copy()
data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
data['Price'] = pd.to_numeric(data['Price'], errors='coerce')
for col in ['Admin 2', 'Market Name', 'Commodity', 'Unit', 'Currency', 'Flag']:
    data[col] = data[col].astype(str).str.strip()

data = data[~data['Flag'].str.contains('forecast', case=False)]     # keep real observations only
data = data.drop(columns='Flag')

is_rate = data['Commodity'].str.lower() == 'exchange rate'
rate_rows = data[is_rate]                 # exchange-rate records (used in Step 4)
prices = data[~is_rate].copy()            # food, fuel and livestock prices

prices['Unit'] = prices['Unit'].str.upper().replace({'HEAD': 'Head'})
prices = prices[prices['Unit'].isin(UNITS) & prices['Currency'].isin(['SOS', 'SLS', 'USD'])]
prices = prices.dropna(subset=['Date', 'Price', 'Admin 2', 'Market Name', 'Commodity'])   # drop rows with missing key fields
prices = prices[(prices['Price'] > 0) & (prices['Date'] >= START_DATE)]

prices['Month'] = prices['Date'].dt.month
prices['Year'] = prices['Date'].dt.year
prices['YM'] = prices['Date'].dt.to_period('M')       # year-month label, e.g. 2024-05
print('Price rows kept:', len(prices), '| from', prices['Date'].min().date(), 'to', prices['Date'].max().date())
print(prices.groupby('Unit').size())


# ======================================================================
# Step 4 — Convert prices to US dollars
# Divide each local price by the exchange rate of the same month.
#  - The monthly rate is the median of that month's exchange-rate records.
#  - A rate more than 20% away from its neighbouring months is treated as a mistake and removed.
#  - Months without a valid rate are filled with the mean rate (mean of valid training months).
# ======================================================================
all_months = pd.period_range(prices['YM'].min(), prices['YM'].max(), freq='M')
last_training_month = pd.Period(TEST_START, 'M') - 1
rate_tables = {}          # the final monthly rate for each currency
month_was_filled = {}     # True where the mean had to be used

for currency in ['SOS', 'SLS']:
    rows = rate_rows[rate_rows['Currency'] == currency]
    monthly = rows.groupby(rows['Date'].dt.to_period('M'))['Price'].median().reindex(all_months)
    neighbours = monthly.rolling(5, center=True, min_periods=3).median()
    monthly[(monthly / neighbours - 1).abs() > 0.20] = np.nan      # remove odd rates
    mean_rate = monthly[:last_training_month].mean()               # mean of valid training months
    month_was_filled[currency] = monthly.isna()
    rate_tables[currency] = monthly.fillna(mean_rate)
    print(f'{currency}: mean rate {mean_rate:,.0f} per USD; {monthly.isna().sum()} of {len(monthly)} months filled')

prices['USD Rate'] = 1.0                       # USD prices need no conversion
for currency in ['SOS', 'SLS']:
    rows_of_currency = prices['Currency'] == currency
    prices.loc[rows_of_currency, 'USD Rate'] = prices.loc[rows_of_currency, 'YM'].map(rate_tables[currency]).values
prices[TARGET] = prices['Price'] / prices['USD Rate']
print('Missing USD prices:', prices[TARGET].isna().sum())


# ======================================================================
# Step 5 — Look at the data (visualisation). Each chart is saved as a picture file.
# ======================================================================

# Chart 1 — How much data do we have? Records per year for each unit.
counts = prices.groupby(['Year', 'Unit']).size().unstack(fill_value=0)[UNITS]
counts.plot(kind='bar', stacked=True, figsize=(11, 3.8), color=['#1f77b4', '#ff7f0e', '#2ca02c'], width=0.85)
plt.title('Price records per year'); plt.xlabel('Year'); plt.ylabel('Number of records'); plt.legend(title='Unit')
plt.tight_layout(); plt.savefig('fig1_records_per_year.png'); plt.close()

# Chart 2 — Exchange rates. Dots = recorded months; crosses = months filled with the mean.
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, currency in zip(axes, ['SOS', 'SLS']):
    rate = rate_tables[currency]; filled = month_was_filled[currency]
    x = rate.index.to_timestamp()
    ax.scatter(x[~filled], rate[~filled], s=8, label='Recorded')
    ax.scatter(x[filled], rate[filled], s=14, marker='x', color='red', label='Filled with mean')
    ax.set_title(f'{currency} per US dollar'); ax.legend(); ax.set_ylabel('Rate')
plt.tight_layout(); plt.savefig('fig2_exchange_rates.png'); plt.close()

# Chart 3 — Price trends. Average yearly price (USD per kg) of the five most-recorded kilogram items.
kg = prices[prices['Unit'] == 'KG']
top5 = kg['Commodity'].value_counts().head(5).index
trend = kg[kg['Commodity'].isin(top5)].groupby(['Year', 'Commodity'])[TARGET].mean().unstack()
trend.plot(figsize=(11, 3.8), marker='o', markersize=3)
plt.title('Average price per kg, top 5 items'); plt.ylabel('USD per kg'); plt.xlabel('Year')
plt.tight_layout(); plt.savefig('fig3_price_trends.png'); plt.close()

# Chart 4 — Seasons. Average price in each calendar month relative to that year's average (1.00 = normal).
recent = prices[prices['Year'] >= 2012].copy()
recent['Relative price'] = recent[TARGET] / recent.groupby(['Commodity', 'Unit', 'Year'])[TARGET].transform('mean')
season = recent.groupby(['Month', 'Unit'])['Relative price'].mean().unstack()[UNITS]
season.plot(kind='bar', figsize=(11, 3.6), width=0.8)
plt.axhline(1, color='black', lw=0.8); plt.ylim(0.8, 1.3)
plt.title('Seasonal pattern by month (2012 onwards)'); plt.xlabel('Month'); plt.ylabel('Relative price')
plt.tight_layout(); plt.savefig('fig4_seasonality.png'); plt.close()

# Chart 5 — Price levels by unit (log scale): why each unit gets its own model.
data_by_unit = [prices.loc[prices['Unit'] == u, TARGET] for u in UNITS]
plt.figure(figsize=(7, 3.8)); plt.boxplot(data_by_unit, showfliers=False); plt.xticks([1, 2, 3], UNITS)
plt.yscale('log'); plt.ylabel('Price in USD (log scale)'); plt.title('Price level by unit')
plt.tight_layout(); plt.savefig('fig5_price_by_unit.png'); plt.close()


# ======================================================================
# Step 6 — Split the data and remove bad records
#  Training data: before TEST_START (1995 - 2024).
#  Test data: from TEST_START (2025 onwards). The models never learn from it.
# Two clean-up rules use training data only, so nothing leaks from the test period:
#  1. A price more than 20 times above or below the usual price of its item is removed (data-entry mistake).
#  2. The most extreme 1% at each end of every item is trimmed (training data only).
# ======================================================================
train_all = prices[prices['Date'] < TEST_START]
test_all = prices[prices['Date'] >= TEST_START]

# usual (median) price of each item, from training data only
usual = train_all.groupby(['Commodity', 'Unit'])[TARGET].median().rename('usual')

def remove_mistakes(table):
    table = table.join(usual, on=['Commodity', 'Unit'])
    too_high = table[TARGET] > 20 * table['usual']
    too_low = table[TARGET] < table['usual'] / 20
    removed = table[too_high | too_low]
    return table[~(too_high | too_low)].drop(columns='usual'), removed

train_all, bad_train = remove_mistakes(train_all)
test_all, bad_test = remove_mistakes(test_all)
print('Impossible prices removed: training', len(bad_train), '| test', len(bad_test))
print(bad_test.groupby(['Market Name', 'Commodity']).size().sort_values(ascending=False).head(5))

# trim the extreme 1% at each end of every item (items with fewer than 10 records are kept as they are)
def trim_extremes(table):
    group = table.groupby(['Commodity', 'Unit'])[TARGET]
    low, high, size = group.transform('quantile', 0.01), group.transform('quantile', 0.99), group.transform('size')
    keep = (size < 10) | ((table[TARGET] >= low) & (table[TARGET] <= high))
    return table[keep]

train = trim_extremes(train_all).reset_index(drop=True)      # training data only
test = test_all.reset_index(drop=True)
print('Training rows:', len(train), '| test rows:', len(test))


# ======================================================================
# Step 7a — The four models and their settings
# The pipeline fills gaps, turns text (market, commodity...) into numbers (one-hot encoding),
# scales Month and Year, then fits the model.
#  START_SETTINGS = fixed settings used in the first version of the study.
#  SETTINGS_TO_TRY = ranges explored by the search.
# ======================================================================
def make_pipeline(model):
    text_steps = Pipeline([('fill', SimpleImputer(strategy='most_frequent')),
                           ('encode', OneHotEncoder(handle_unknown='ignore'))])
    number_steps = Pipeline([('fill', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    prepare = ColumnTransformer([('text', text_steps, TEXT_FEATURES), ('numbers', number_steps, NUMBER_FEATURES)])
    return Pipeline([('prepare', prepare), ('model', model)])

MODELS = {'Linear Regression': LinearRegression(),
          'Random Forest': RandomForestRegressor(random_state=42, n_jobs=-1),
          'XGBoost': XGBRegressor(random_state=42, n_jobs=-1),
          'SVR': SVR()}

START_SETTINGS = {'Linear Regression': {},
                  'Random Forest': {'n_estimators': 300, 'min_samples_leaf': 2},
                  'XGBoost': {'n_estimators': 350, 'learning_rate': 0.05, 'max_depth': 6, 'subsample': 0.85, 'colsample_bytree': 0.85},
                  'SVR': {'C': 20, 'epsilon': 0.05, 'gamma': 'scale'}}

SETTINGS_TO_TRY = {'Linear Regression': {},
                   'Random Forest': {'n_estimators': [100, 200, 300], 'min_samples_leaf': [1, 2, 4],
                                     'max_depth': [None, 12, 20], 'max_features': ['sqrt', 0.5, 1.0]},
                   'XGBoost': {'n_estimators': [200, 350, 500], 'learning_rate': [0.03, 0.05, 0.1],
                               'max_depth': [4, 6, 8], 'subsample': [0.7, 0.85, 1.0], 'colsample_bytree': [0.7, 0.85, 1.0]},
                   'SVR': {'C': [1, 5, 20, 50], 'epsilon': [0.01, 0.05, 0.1], 'gamma': ['scale', 0.01, 0.05]}}


# ======================================================================
# Step 7b — Helper functions
# (1) rolling cross-validation rounds, (2) error scores, (3) simple comparison rules ("baselines")
# ======================================================================
def cv_rounds(dates):
    """Rolling cross-validation: each round trains on the past and checks the next 6 months."""
    month = dates.dt.to_period('M').reset_index(drop=True)
    last = month.max()
    rounds = []
    for k in range(CV_FOLDS - 1, -1, -1):
        check_end = last - k * CV_MONTHS
        check_start = check_end - CV_MONTHS + 1
        train_rows = np.where(month < check_start)[0]
        check_rows = np.where((month >= check_start) & (month <= check_end))[0]
        if len(train_rows) > 50 and len(check_rows) > 10:
            rounds.append((train_rows, check_rows))
    return rounds

def scores(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return {'MAE': mean_absolute_error(actual, predicted),
            'RMSE': mean_squared_error(actual, predicted) ** 0.5,
            'R2': r2_score(actual, predicted),
            'MAPE %': np.mean(np.abs((actual - predicted) / actual)) * 100}

SERIES = ['Market Name', 'Commodity', 'Unit', 'Currency']      # one price series = one item in one market

def add_baselines(train_part, test_part):
    """Simple rules: last known price / same month last year / average price."""
    out = test_part.copy()
    out['Last price'] = out.join(train_part.sort_values('Date').groupby(SERIES)[TARGET].last().rename('x'), on=SERIES)['x']
    last_year = train_part[train_part['Year'] == train_part['Year'].max()]
    out['Same month last year'] = out.join(last_year.groupby(SERIES + ['Month'])[TARGET].mean().rename('x'), on=SERIES + ['Month'])['x']
    out['Average price'] = out.join(train_part.groupby(SERIES)[TARGET].mean().rename('x'), on=SERIES)['x']
    return out


# ======================================================================
# Step 8 — Tune, cross-validate and test (the slow step)
# For every unit and every model:
# 1. Score the starting settings with cross-validation.
# 2. Search several settings and keep the one with the lowest cross-validation error (RMSE).
# 3. Train the best version on all training data and score it on the unseen test months.
# ======================================================================
import time
cv_rows, test_rows, best_settings, trained, saved_predictions = [], [], {}, {}, {}

for unit in UNITS:
    train_u = train[train['Unit'] == unit].sort_values('Date').reset_index(drop=True)
    test_u = add_baselines(train_u, test[test['Unit'] == unit])
    rounds = cv_rounds(train_u['Date'])
    seen = test_u['Last price'].notna()          # test rows whose market/item was seen in training
    print(f'\n== {unit}: {len(train_u):,} training rows, {len(test_u):,} test rows ==')

    for name, model in MODELS.items():
        start = time.time()
        pipe = make_pipeline(clone(model))
        pipe.set_params(**{'model__' + k: v for k, v in START_SETTINGS[name].items()})
        start_cv = -cross_val_score(pipe, train_u[FEATURES], train_u[TARGET], cv=rounds,
                                    scoring='neg_root_mean_squared_error').mean()

        grid = SETTINGS_TO_TRY[name]
        if grid:
            tries = min(SEARCH_TRIES[name], int(np.prod([len(v) for v in grid.values()])))
            search = RandomizedSearchCV(make_pipeline(clone(model)), {'model__' + k: v for k, v in grid.items()},
                                        n_iter=tries, cv=rounds, scoring='neg_root_mean_squared_error', random_state=42)
            search.fit(train_u[FEATURES], train_u[TARGET])
            best, best_cv = search.best_estimator_, -search.best_score_
            best_settings[(unit, name)] = {k.replace('model__', ''): v for k, v in search.best_params_.items()}
        else:
            best, best_cv = make_pipeline(clone(model)).fit(train_u[FEATURES], train_u[TARGET]), start_cv
            best_settings[(unit, name)] = {}

        trained[(unit, name)] = best
        predicted = np.maximum(best.predict(test_u[FEATURES]), 0)       # prices cannot be negative
        saved_predictions[(unit, name)] = predicted
        test_rows.append({'Unit': unit, 'Method': name, 'Rows': int(seen.sum()),
                          **scores(test_u.loc[seen, TARGET], predicted[seen.values])})
        cv_rows.append({'Unit': unit, 'Model': name, 'CV error (start settings)': start_cv, 'CV error (tuned)': best_cv,
                        'Best settings': json.dumps(best_settings[(unit, name)], default=str)})
        print(f'  {name:18s} CV error {start_cv:.3f} -> {best_cv:.3f}   ({time.time() - start:.0f} s)')

    for rule in ['Last price', 'Same month last year', 'Average price']:
        ok = test_u[rule].notna()
        test_rows.append({'Unit': unit, 'Method': 'Rule: ' + rule, 'Rows': int(ok.sum()),
                          **scores(test_u.loc[ok, TARGET], test_u.loc[ok, rule])})
    saved_predictions[(unit, 'test table')] = test_u

cv_table = pd.DataFrame(cv_rows)
test_table = pd.DataFrame(test_rows)
print('\nFinished.')


# ======================================================================
# Step 9a — Results: cross-validation (tuning) table
# How well each model predicted later months it had not been trained on (inside 1995-2024),
# before and after tuning. CV error = typical mistake in USD (RMSE); lower is better.
# Compare models only within the same unit.
# ======================================================================
def explain_cv(row):
    change = (row['CV error (tuned)'] / row['CV error (start settings)'] - 1) * 100
    text = 'Tuning made little difference. ' if abs(change) < 1 else (f'Tuning cut the error by {-change:.0f}%. ' if change < 0 else 'Tuning did not help. ')
    best = cv_table[cv_table['Unit'] == row['Unit']]['CV error (tuned)'].min()
    return text + ('Lowest error in this unit, so it is chosen.' if row['CV error (tuned)'] == best else 'Not the lowest error in this unit.')

cv_show = cv_table.drop(columns='Best settings').round(3)
cv_show['Explanation'] = cv_table.apply(explain_cv, axis=1)
print(cv_show.to_string())


# ======================================================================
# Step 9b — Results: test on unseen months (2025 onwards)
# MAE = average mistake (USD); RMSE = like MAE but punishes big mistakes; R2 = share of price
# changes explained (1 perfect, 0 = no better than the average); MAPE % = mistake as % of price.
# A model is only worth using if its RMSE is lower than the rule "Last price".
# ======================================================================
RULE_TEXT = {'Rule: Last price': 'Simple rule: assume the price stays as in the last known month.',
             'Rule: Same month last year': 'Simple rule: assume the price equals the same month of the last training year.',
             'Rule: Average price': 'Simple rule: assume the price equals the long-run average of that market and item.'}

def explain_test(row, last_price_rmse):
    if row['Method'] in RULE_TEXT:
        return RULE_TEXT[row['Method']]
    change = (row['RMSE'] / last_price_rmse - 1) * 100
    versus = f'{abs(change):.0f}% {"lower" if change < 0 else "higher"} error than the last-price rule'
    if row['R2'] < 0:
        fit = 'worse than simply guessing the average price'
    elif row['R2'] < 0.3:
        fit = 'explains little of the price variation'
    elif row['R2'] < 0.7:
        fit = 'explains part of the price variation'
    else:
        fit = 'explains most of the price variation'
    return f'{versus.capitalize()}; {fit}.'

result_tables = {}
for unit in UNITS:
    table = test_table[test_table['Unit'] == unit].sort_values('RMSE').drop(columns='Unit').round(3).reset_index(drop=True)
    last_rmse = table.loc[table['Method'] == 'Rule: Last price', 'RMSE'].iloc[0]
    table['Explanation'] = table.apply(lambda row: explain_test(row, last_rmse), axis=1)
    result_tables[unit] = table
    print(f'\n------ {unit} ------')
    print(table.to_string())

print('\nPLAIN-LANGUAGE SUMMARY')
for unit in UNITS:
    t = test_table[test_table['Unit'] == unit].set_index('Method')
    models_only = t[~t.index.str.startswith('Rule')]
    best_model = models_only['RMSE'].idxmin()
    rule_rmse = t.loc['Rule: Last price', 'RMSE']
    verdict = 'BETTER than' if models_only.loc[best_model, 'RMSE'] < rule_rmse else 'NOT better than'
    print(f"{unit}: the best model on the test months is {best_model} (RMSE {models_only.loc[best_model, 'RMSE']:.3f}); "
          f"this is {verdict} the simple rule 'price stays at the last known value' (RMSE {rule_rmse:.3f}).")
pd.concat(result_tables, names=['Unit']).reset_index(level=0).to_csv('test_results_explained.csv', index=False)


# ======================================================================
# Step 10 — Visualise the results (charts are saved as picture files)
# ======================================================================

# Chart 6 — Test error of every method. Orange = simple rules, blue = machine-learning models.
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, unit in zip(axes, UNITS):
    t = test_table[test_table['Unit'] == unit].sort_values('RMSE')
    colours = ['#ff7f0e' if m.startswith('Rule') else '#1f77b4' for m in t['Method']]
    ax.barh(t['Method'].str.replace('Rule: ', ''), t['RMSE'], color=colours)
    ax.invert_yaxis(); ax.set_title(f'{unit}: test RMSE (lower is better)'); ax.set_xlabel('USD')
plt.tight_layout(); plt.savefig('fig6_test_error.png'); plt.close()

# Chart 7 — Did tuning help? Cross-validation error before and after the search.
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, unit in zip(axes, UNITS):
    t = cv_table[cv_table['Unit'] == unit].set_index('Model')[['CV error (start settings)', 'CV error (tuned)']]
    t.plot(kind='bar', ax=ax, color=['#bbbbbb', '#1f77b4'], legend=(unit == 'KG'))
    ax.set_title(unit); ax.set_xlabel(''); ax.set_ylabel('CV error (USD)')
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout(); plt.savefig('fig7_tuning_effect.png'); plt.close()

# Chart 8 — Predicted vs. real prices (test months), best model of each unit.
best_model_for = cv_table.loc[cv_table.groupby('Unit')['CV error (tuned)'].idxmin()].set_index('Unit')['Model']
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, unit in zip(axes, UNITS):
    name = best_model_for[unit]
    table = saved_predictions[(unit, 'test table')]
    ax.scatter(table[TARGET], saved_predictions[(unit, name)], s=5, alpha=0.4)
    top = max(table[TARGET].max(), saved_predictions[(unit, name)].max())
    ax.plot([0, top], [0, top], color='red', lw=1)
    ax.set_title(f'{unit}: {name}'); ax.set_xlabel('Real price (USD)'); ax.set_ylabel('Predicted price (USD)')
plt.tight_layout(); plt.savefig('fig8_predicted_vs_real.png'); plt.close()

# Chart 9 — Average KG price by month, real vs. predicted.
name = best_model_for['KG']
table = saved_predictions[('KG', 'test table')].copy()
table['Predicted'] = saved_predictions[('KG', name)]
table['Last price rule'] = table['Last price']
monthly = table.groupby('YM')[[TARGET, 'Predicted', 'Last price rule']].mean()
monthly.index = monthly.index.to_timestamp()
monthly.rename(columns={TARGET: 'Real'}).plot(figsize=(11, 3.8), marker='o', markersize=3)
plt.title(f'KG: average monthly price in the test period ({name})'); plt.ylabel('USD per kg')
plt.tight_layout(); plt.savefig('fig9_monthly_real_vs_predicted.png'); plt.close()


# ======================================================================
# Step 11 — Train the final models and save them
# The best model for each unit (lowest cross-validation error) is retrained on ALL available
# data, including 2025-2026, using the same cleaning rules, then saved.
# ======================================================================
everything = pd.concat([train_all, test_all], ignore_index=True)       # training + test data, mistakes removed
everything = trim_extremes(everything)

final_models, info = {}, {}
for unit in UNITS:
    name = best_model_for[unit]
    rows = everything[everything['Unit'] == unit]
    model = make_pipeline(clone(MODELS[name]))
    model.set_params(**{'model__' + k: v for k, v in best_settings[(unit, name)].items()})
    final_models[unit] = model.fit(rows[FEATURES], rows[TARGET])
    mae = test_table[(test_table['Unit'] == unit) & (test_table['Method'] == name)]['MAE'].iloc[0]
    info[unit] = {'model': name, 'test_mae': float(mae), 'rows': len(rows)}
    print(f'{unit}: {name} trained on {len(rows):,} rows')

known_items = everything[['Admin 2', 'Market Name', 'Commodity', 'Unit', 'Currency']].drop_duplicates()
joblib.dump({'models': final_models, 'info': info, 'items': known_items, 'last_date': str(everything['Date'].max().date())},
            'food_price_models_by_unit.joblib')
cv_table.to_csv('cross_validation_results.csv', index=False)
print('Saved: food_price_models_by_unit.joblib')


# ======================================================================
# Step 12 — Predict a price
# Choose a town, market, commodity, month and year by typing a number. The answer is in US dollars
# per unit with the typical error on unseen months. Years after the last year in the data are
# extrapolations: tree-based models tend to repeat the latest level.
# ======================================================================
def predict_price(town, market, commodity, month, year):
    item = known_items[(known_items['Admin 2'] == town) & (known_items['Market Name'] == market) &
                       (known_items['Commodity'] == commodity)].iloc[0]
    row = pd.DataFrame([{'Admin 2': town, 'Market Name': market, 'Commodity': commodity,
                         'Month': month, 'Year': year, 'Currency': item['Currency'], 'Unit': item['Unit']}])
    return max(float(final_models[item['Unit']].predict(row[FEATURES])[0]), 0), item['Unit']

def ask(question, options, sort=True):
    options = sorted(options) if sort else list(options)
    for number, option in enumerate(options, 1):
        print(f'  {number}. {option}')
    while True:
        answer = input(question + ' (type the number): ').strip()
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print('  Please type one of the numbers above.')

town = ask('Town', known_items['Admin 2'].unique())
market = ask('Market', known_items[known_items['Admin 2'] == town]['Market Name'].unique())
commodity = ask('Commodity', known_items[(known_items['Admin 2'] == town) & (known_items['Market Name'] == market)]['Commodity'].unique())
month = ask('Month', range(1, 13), sort=False)
year = int(input('Year (for example 2026): '))
price, unit = predict_price(town, market, commodity, int(month), year)
print(f'\nPredicted price of {commodity} in {market}, {month:02d}/{year}: ${price:.2f} per {unit}')
print(f"Typical error on unseen months: about ${info[unit]['test_mae']:.2f} (model: {info[unit]['model']})")
