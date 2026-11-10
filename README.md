# Somalia Food Price Predictor

Streamlit app and MSc thesis code: *Food Price Prediction Using Machine Learning in Somalia* (SIMAD, 2026).

## What the app does
1. Upload the WFP/HDX food price CSV (columns `date, admin2, market, commodity, unit, currency, price, priceflag`).
2. Cleans the data (records from 15 Jan 1995, units kg / litre / head) and converts prices to USD with the exchange rate of the same month (missing months use the mean training-period rate).
3. **Data visualization**: price trend, spread by unit, seasonality, records per year.
4. Trains Linear Regression, Random Forest, XGBoost and SVR per unit, with rolling cross-validation (**hyperparameter tuning** in the sidebar's Full mode).
5. **Results table** tested on 2025+ months, compared with simple rules, each with a plain-English explanation.
6. Predicts the price for a chosen town, market, commodity, month and year.

## Files
- `app.py` – Streamlit interface
- `pipeline.py` – all data and model logic (no Streamlit)
- `test.py` – tests (`pytest`)

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`.
