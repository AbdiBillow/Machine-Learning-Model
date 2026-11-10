"""Somalia Food Price Predictor - Streamlit app (uses pipeline.py)."""
import io

import joblib
import matplotlib
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import pipeline as pl  # noqa: E402

st.set_page_config(page_title="Somalia Food Price Predictor", page_icon="⌁", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--ink:#17213a;--muted:#68738a;--line:#dfe5ee;--bg:#f4f7fb;--blue:#1967d2;--green:#137a5b;}
html,body,[class*="css"]{font-family:'Inter',sans-serif}.stApp{background:var(--bg)}
[data-testid="stHeader"]{background:rgba(244,247,251,.88);backdrop-filter:blur(10px)}
.block-container{max-width:1180px;padding-top:1.4rem;padding-bottom:4rem}
.brand{display:flex;align-items:center;gap:12px;background:#fff;border:1px solid var(--line);border-radius:15px;padding:13px 17px;margin-bottom:26px;box-shadow:0 6px 22px rgba(24,39,75,.04)}
.brand-mark{width:42px;height:42px;border-radius:12px;background:#195bc2;color:#fff;display:grid;place-items:center;font-size:21px}.brand b{font-size:17px;color:var(--ink)}.brand small{display:block;color:var(--muted);font-size:12px;margin-top:2px}
.hero{display:flex;justify-content:space-between;align-items:end;gap:24px;margin:0 0 24px}.eyebrow{font-size:12px;letter-spacing:.14em;font-weight:800;color:var(--blue)}.hero h1{font-size:38px;line-height:1.12;letter-spacing:-.035em;color:var(--ink);margin:7px 0 10px}.hero p{color:var(--muted);font-size:16px;line-height:1.6;max-width:700px;margin:0}.rate-card{background:#eaf2ff;border:1px solid #cfe0fa;padding:15px 18px;border-radius:14px;min-width:235px}.rate-card span,.rate-card small{color:#5d6b82;font-size:12px}.rate-card b{display:block;color:var(--ink);font-size:15px;margin:3px 0}
.steps{display:grid;grid-template-columns:repeat(4,1fr);background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 22px;margin-bottom:20px}.step{display:flex;align-items:center;gap:9px;color:#8b94a6;font-weight:700;font-size:14px}.step i{font-style:normal;width:26px;height:26px;border-radius:50%;background:#edf0f5;display:grid;place-items:center;font-size:12px}.step.on{color:var(--green)}.step.on i{background:#ddf5ec}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border-color:var(--line)!important;border-radius:16px!important;box-shadow:0 8px 24px rgba(24,39,75,.035)}
.section-head{display:flex;align-items:center;gap:11px;margin-bottom:12px}.section-icon{width:40px;height:40px;border-radius:11px;background:#eaf2ff;color:var(--blue);display:grid;place-items:center;font-size:19px}.section-head h2{font-size:17px;color:var(--ink);margin:0}.section-head p{font-size:13px;color:var(--muted);margin:3px 0 0}
.success-note{display:flex;gap:9px;background:#f0faf6;border:1px solid #cfeadd;color:var(--green);padding:11px 12px;border-radius:10px;font-size:13px;margin:10px 0}.success-note b{display:block}.success-note span{display:block;color:#5c786e;font-size:12px;margin-top:2px}
.best-note{background:#eef5ff;border:1px solid #d4e4fa;border-radius:10px;padding:12px;color:#24466f;font-size:13px;margin-top:10px}.best-note b{color:#1967d2}.best-note span{color:#5e7188}
.result{background:linear-gradient(105deg,#102b53,#184d79);color:#fff;border-radius:14px;padding:22px 24px;margin-top:16px}.result small{font-size:11px;letter-spacing:.12em;color:#b9d2eb;font-weight:800}.result strong{display:block;font-size:34px;margin:4px 0}.result strong span{font-size:14px;color:#c5d8e9}.result p{color:#c5d8e9;margin:0;font-size:13px}
.disclaimer{font-size:12px;color:#798398;line-height:1.55;margin-top:14px}
div.stButton>button{border-radius:10px;font-weight:700;min-height:43px}div.stButton>button[kind="primary"]{background:#1967d2;border-color:#1967d2}.stDownloadButton>button{border-radius:10px;font-weight:700}
[data-testid="stFileUploaderDropzone"]{background:#f9fbfe;border:1.5px dashed #b8c4d6;border-radius:13px}.stDataFrame{border:1px solid #e3e8f0;border-radius:10px;overflow:hidden}
@media(max-width:800px){.hero{display:block}.rate-card{display:none}.steps{padding:12px}.step{font-size:12px}.hero h1{font-size:30px}.block-container{padding-left:1rem;padding-right:1rem}}
</style>
""", unsafe_allow_html=True)


def section_header(icon, title, subtitle):
    st.markdown(
        f'<div class="section-head"><span class="section-icon">{icon}</span>'
        f'<div><h2>{title}</h2><p>{subtitle}</p></div></div>',
        unsafe_allow_html=True,
    )


def success_note(title, detail):
    st.markdown(
        f'<div class="success-note">✓<div><b>{title}</b><span>{detail}</span></div></div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Reading file...")
def load_file(content):
    return pl.read_price_file(io.BytesIO(content))


def prepare(raw, test_start_text):
    """Clean, convert to USD and split. Returns everything the later steps need."""
    prices, rate_rows = pl.clean_prices(raw)
    test_start = pd.Timestamp(test_start_text)
    last_train = (test_start - pd.Timedelta(days=1)).to_period("M")
    prices, rate_tables, filled, mean_rates = pl.convert_to_usd(prices, rate_rows, last_train)
    split = pl.split_and_clean(prices, test_start)
    return prices, split, mean_rates, filled


st.markdown(
    '<div class="brand"><span class="brand-mark">⌁</span><div><b>FoodPrice ML</b>'
    "<small>Somalia market intelligence</small></div></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Training mode", ["Fast (recommended online)", "Full tuning (slow)"],
                    help="Full tuning searches more model settings with cross-validation. "
                         "It can take many minutes on the free Streamlit Cloud.")
    tune = mode.startswith("Full")
    st.caption("Prices are converted to US dollars with the exchange-rate records of the same month. "
               "Months with no valid rate use the mean training-period rate.")

st.markdown(
    '<div class="hero"><div><div class="eyebrow">MACHINE LEARNING · FOOD SECURITY</div>'
    "<h1>Somalia Food Price Predictor</h1>"
    "<p>Upload the WFP/HDX price file, compare four models against simple rules, "
    "and predict the price of a food item in a market.</p></div></div>",
    unsafe_allow_html=True,
)

uploaded = st.file_uploader("Upload the WFP food price CSV (HDX format)", type=["csv"])
ss = st.session_state

if uploaded is None:
    st.info("Upload the CSV file to start.")
    st.stop()

try:
    raw = load_file(uploaded.getvalue())
except Exception as error:  # noqa: BLE001
    st.error(f"Could not read the file: {error}")
    st.stop()

try:
    all_prices, _ = pl.clean_prices(raw)
except Exception as error:  # noqa: BLE001
    st.error(f"Could not clean the file: {error}")
    st.stop()

default_start = pl.default_test_start(all_prices)
steps = [("Upload", True), ("Prepare", "prepared" in ss), ("Train", "result" in ss), ("Predict", "result" in ss)]
st.markdown(
    '<div class="steps">' + "".join(
        f'<div class="step {"on" if on else ""}"><i>{n}</i>{name}</div>' for n, (name, on) in enumerate(steps, 1))
    + "</div>", unsafe_allow_html=True)

left, right = st.columns([1, 1.3], gap="large")

with left:
    with st.container(border=True):
        section_header("▤", "Dataset", "Records from 15 January 1995 in kg, litre or head units")
        test_start_text = st.date_input("Test period starts on", value=default_start.date(),
                                        min_value=all_prices["Date"].min().date(),
                                        max_value=all_prices["Date"].max().date()).isoformat()
        try:
            prices, split, mean_rates, filled = prepare(raw, test_start_text)
            ss["prepared"] = True
        except Exception as error:  # noqa: BLE001
            st.error(f"Could not prepare the data: {error}")
            st.stop()
        success_note(f"{len(prices):,} price records",
                     f"{prices['Date'].min():%d %b %Y} to {prices['Date'].max():%d %b %Y}; "
                     f"{len(split['train']):,} for training, {len(split['test_all']):,} for testing")
        st.caption(f"Mean rates used to fill missing months: 1 USD = {mean_rates['SOS']:,.0f} SOS; "
                   f"{mean_rates['SLS']:,.0f} SLS.")
        st.dataframe(prices[["Date", "Admin 2", "Market Name", "Commodity", "Unit", "Currency", "Price", "Price_USD"]]
                     .head(8), hide_index=True, use_container_width=True)
        if st.button("▶ Train & compare models", type="primary", use_container_width=True):
            bar = st.progress(0.0, text="Starting...")
            try:
                cv, test, best, settings, _ = pl.train_and_compare(
                    split, tune=tune, progress=lambda f, t: bar.progress(min(f, 1.0), text=t))
                models, info, items, everything = pl.final_models(split, best, settings, test)
            except Exception as error:  # noqa: BLE001
                bar.empty()
                st.error(f"Training failed: {error}")
                st.stop()
            bar.empty()
            ss["result"] = dict(cv=cv, test=test, best=best, models=models, info=info, items=items,
                                everything=everything)
            st.rerun()

with right:
    with st.container(border=True):
        section_header("◔", "Model comparison", "Tested on months the models have not seen")
        result = ss.get("result")
        if not result:
            st.write("Press **Train & compare models** to see the results.")
        else:
            test = result["test"]
            show = test.drop(columns="Explanation").copy()
            for col in ["MAE", "RMSE"]:
                show[col] = show[col].round(4)
            show["R2"] = show["R2"].round(3)
            show["MAPE %"] = show["MAPE %"].round(1)
            show["Unit"] = show["Unit"].map(pl.UNIT_LABELS)
            st.dataframe(show, hide_index=True, use_container_width=True)
            for unit, name in result["best"].items():
                info = result["info"][unit]
                st.markdown(f'<div class="best-note"><b>{pl.UNIT_LABELS[unit]}</b>: best model by cross-validation is '
                            f"<b>{name}</b> <span>(test MAE ${info['test_mae']:.3f})</span></div>",
                            unsafe_allow_html=True)
            last = test[test["Method"] == "Rule: Last price"].set_index("Unit")["RMSE"]
            lines = []
            for unit, name in result["best"].items():
                mine = test[(test["Unit"] == unit) & (test["Method"] == name)]["RMSE"]
                if len(mine) and unit in last.index and mine.iloc[0] >= last[unit]:
                    lines.append(pl.UNIT_LABELS[unit])
            if lines:
                st.warning("For " + ", ".join(lines) + ", the simple 'last price' rule was at least as accurate as "
                           "the chosen model on the test months. Treat predictions as estimates.")
            buffer = io.BytesIO()
            joblib.dump({"models": result["models"], "items": result["items"]}, buffer)
            st.download_button("⬇ Download trained models (.joblib)", buffer.getvalue(),
                               file_name="food_price_models.joblib", use_container_width=True)

with st.container(border=True):
    section_header("▥", "Data visualization", "Charts of the cleaned data in US dollars (before training)")
    tabs = st.tabs(["Price trend", "Price spread by unit", "Seasonality", "Records per year"])
    with tabs[0]:
        names = sorted(prices["Commodity"].unique())
        pick = st.selectbox("Commodity", names, index=0, key="viz_item")
        one = prices[prices["Commodity"] == pick]
        monthly = one.groupby(one["Date"].dt.to_period("M").dt.to_timestamp())[pl.TARGET].mean()
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.plot(monthly.index, monthly.values, color="#1967d2")
        ax.axvline(pd.Timestamp(test_start_text), color="#c0392b", ls="--", label="Test period starts")
        ax.set_ylabel("Average price (USD)")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Plain English: the blue line is the average monthly price of this item. "
                   "The red dashed line separates the months used to train the models from the months used to test them.")
    with tabs[1]:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        units_here = [u for u in pl.UNITS if (prices["Unit"] == u).any()]
        ax.boxplot([prices.loc[prices["Unit"] == u, pl.TARGET] for u in units_here], showfliers=False)
        ax.set_xticks(range(1, len(units_here) + 1))
        ax.set_xticklabels([pl.UNIT_LABELS[u] for u in units_here])
        ax.set_ylabel("Price (USD)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Plain English: each box shows where most prices lie. Livestock (per head) costs far more than "
                   "food sold by the kg or litre, which is why each unit gets its own model.")
    with tabs[2]:
        by_month = prices.groupby("Month")[pl.TARGET].mean()
        by_month = by_month / by_month.mean()
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.bar(by_month.index, by_month.values, color="#137a5b")
        ax.axhline(1, color="grey", lw=1)
        ax.set_xlabel("Month")
        ax.set_ylabel("Price vs yearly average")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Plain English: bars above the line mean prices are usually higher than average in that month.")
    with tabs[3]:
        per_year = prices.groupby("Year").size()
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.bar(per_year.index, per_year.values, color="#68738a")
        ax.set_ylabel("Price records")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Plain English: more records in a year means the models have more evidence about that period.")

result = ss.get("result")
with st.container(border=True):
    section_header("⚙", "Hyperparameter tuning", "How the model settings were chosen with cross-validation")
    st.write("Each model has settings (for example, the number of trees). Cross-validation trains on the past and checks "
             "the next 6 months, three times, and the settings with the lowest error win. Switch to "
             "**Full tuning** in the sidebar to search more settings.")
    if not result:
        st.write("Train the models to see the tuning results.")
    else:
        cv = result["cv"].copy()
        cv["Unit"] = cv["Unit"].map(pl.UNIT_LABELS)
        cv["Settings"] = cv["Settings"].astype(str)
        st.dataframe(cv.round(4), hide_index=True, use_container_width=True)
        st.caption("CV RMSE = average error in US dollars on the cross-validation checks (lower is better). "
                   "'start' uses default settings, 'tuned' uses the best settings found.")

with st.container(border=True):
    section_header("▦", "Results table and interpretation", "Accuracy on months the models have never seen")
    if not result:
        st.write("Train the models to see the results.")
    else:
        full = result["test"].copy()
        full["Unit"] = full["Unit"].map(pl.UNIT_LABELS)
        for col in ["MAE", "RMSE"]:
            full[col] = full[col].round(4)
        full["R2"] = full["R2"].round(3)
        full["MAPE %"] = full["MAPE %"].round(1)
        st.dataframe(full, hide_index=True, use_container_width=True)
        st.markdown("**How to read it (plain English)**")
        st.markdown("- **MAE**: on average, the prediction is this many US dollars away from the real price.\n"
                    "- **RMSE**: like MAE but punishes big misses more. Lower is better.\n"
                    "- **R2**: share of price movement explained. 1 is perfect; below 0 is worse than guessing the average.\n"
                    "- **MAPE %**: average miss as a percentage of the real price.\n"
                    "- **Rule rows**: simple rules with no machine learning. A model is only useful if it beats them.")
        for unit, name in result["best"].items():
            t = result["test"]
            mine = t[(t["Unit"] == unit) & (t["Method"] == name)].iloc[0]
            rule = t[(t["Unit"] == unit) & (t["Method"] == "Rule: Last price")]
            text = (f"**{pl.UNIT_LABELS[unit]}**: the chosen model is **{name}**, off by about "
                    f"${mine['MAE']:.3f} on average ({mine['MAPE %']:.0f}% of the price).")
            if len(rule):
                better = mine["RMSE"] < rule.iloc[0]["RMSE"]
                text += (" It beat the 'last price' rule." if better else
                         " The simple 'last price' rule did as well or better, so recent prices are a strong guide.")
            st.markdown("- " + text)


with st.container(border=True):
    section_header("◎", "Price prediction", "Choose a market, item and month")
    result = ss.get("result")
    if not result:
        st.write("Train the models first.")
    else:
        items = result["items"]
        years = result["everything"]["Year"]
        unit = st.selectbox("Unit", [u for u in pl.UNITS if u in result["models"]],
                            format_func=lambda u: pl.UNIT_LABELS[u])
        scope = items[items["Unit"] == unit]
        c1, c2, c3 = st.columns(3)
        town = c1.selectbox("Town", sorted(scope["Admin 2"].unique()))
        market_list = sorted(scope[scope["Admin 2"] == town]["Market Name"].unique())
        market = c2.selectbox("Market", market_list)
        commodity = c3.selectbox("Commodity", sorted(
            scope[(scope["Admin 2"] == town) & (scope["Market Name"] == market)]["Commodity"].unique()))
        c4, c5 = st.columns(2)
        month = c4.selectbox("Month", list(range(1, 13)), format_func=lambda m: pd.Timestamp(2000, m, 1).strftime("%B"))
        year = c5.number_input("Year", min_value=1995, max_value=2100, value=int(years.max()), step=1)
        if st.button("Predict price", type="primary"):
            try:
                value, u = pl.predict_price(result["models"], items, town, market, commodity, month, year)
                st.markdown(f'<div class="result"><small>PREDICTED PRICE</small><strong>${value:,.3f} '
                            f"<span>per {pl.UNIT_LABELS[u]}</span></strong><p>{commodity}, {market}, "
                            f"{pd.Timestamp(2000, int(month), 1):%B} {int(year)}</p></div>", unsafe_allow_html=True)
                if year > years.max() + 1:
                    st.warning("This year is well beyond the training data, so the estimate is uncertain.")
            except Exception as error:  # noqa: BLE001
                st.error(str(error))

st.markdown('<p class="disclaimer">Predictions are statistical estimates based on the uploaded historical data '
            "and exchange-rate assumptions. They should support, not replace, market monitoring and professional "
            "judgment.</p>", unsafe_allow_html=True)
