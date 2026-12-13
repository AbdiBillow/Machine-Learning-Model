# Somalia food price outlook · Version 4

[Open the V4 application](https://somalia-food-price-outlook-v4.streamlit.app/)

The Streamlit app serves published V4 forecasts. Training runs in the separate Somalia_Food_Price_Forecasting_V4.ipynb Colab notebook. Only publish an archive you produced and reviewed. The app reads forecasts without executing uploaded models.

## First deployment

1. Use a dedicated Supabase project. Run setup.sql once in SQL Editor. The three PostgreSQL tables hold access levels, the archive index and publication history. The private somalia-v4 bucket holds files. Keep all tables and objects closed to anonymous and authenticated clients. Disable public signup in Supabase Auth.
2. In Authentication → Users create a confirmed administrator with a strong password. Copy the account UUID and run the commented insert at the bottom of setup.sql with that UUID. Never grant a role based only on an email address.
3. In Streamlit Community Cloud choose branch streamlit-v4 and path v4/app.py. Leave the main branch deployment unchanged. Under the V4 app settings → Secrets enter the project URL and legacy JWT keys below. Never commit the values to GitHub. Restrict repository write access and Streamlit management to trusted administrators.
   
       SUPABASE_URL = "https://PROJECT_REF.supabase.co"
       SUPABASE_ANON_KEY = "LEGACY_ANON_JWT"
       SUPABASE_SERVICE_ROLE_KEY = "LEGACY_SERVICE_ROLE_JWT"

4. Sign in and open Access. Create a User only after verifying the recipient and deliver the initial password securely. You can also assign an existing Supabase account, promote, demote or suspend another account. Suspension applies on the next server interaction. Manage password recovery in Supabase Auth. Sessions require a new login after token expiry.
5. Test a separate User login. Confirm only Forecasts appears. Check that the selected USD result matches the same row in future_forecasts.csv.

## Monthly update

Use UTF-8 CSV files with ISO dates. Keep consistent names and units across batches. Preview and archive one batch at a time.

| Source | Columns |
|---|---|
| Prices | Date,Region,District,Market,Commodity,Unit,PriceType,Price_USD |
| Local currency prices | Date,Region,District,Market,Commodity,Unit,PriceType,Price,Currency |
| Exchange rates | Date,Currency,Rate (local units per USD) |
| Rainfall, Conflict, World prices | Date,AvailableDate,Feature,Region,District,Market,Value |

Use KG, L or Head for the supplied V4 notebook. WFP admin1, admin2 and usdprice map to Region, District and Price_USD. USD takes priority. For local prices supply exchange rates separately. Never mix local and USD layouts within one export. Monthly records with the same series and month use the last uploaded row, so aggregate multiple observations before upload. Earlier files remain downloadable.

For external series, leave unused geography fields empty. Keep a consistent geographic scope per feature and distinguish commodity-specific features such as WorldRiceUSD and WorldWheatUSD. AvailableDate must reflect when the value was actually available.

1. In Data & models select the source batches. Exclude incorrect batches. Build and download training.zip. Extract it and upload the CSVs into a fresh Colab runtime.
2. Set PRICE_CSV to '/content/prices.csv'. Set EXTERNAL_CSV and FX_CSV to '/content/external.csv' and '/content/fx.csv' when provided. Leave unused paths empty. Keep DEMO false. Review validation dates, coverage and performance against baseline rules. Run all 13 steps.
3. Download v4_results.zip from Colab. It must contain manifest.json, models.joblib and future_forecasts.csv at the archive root. Check your project's file size limit before upload. The app accepts forecast CSVs up to 30 MB inside the release.
4. Upload → Model release → Archive validated upload. In Data & models choose the release, inspect the preview and metrics, then publish. Select a previous version and publish again to roll back. Uploading source files alone never changes live forecasts.
5. Forecasts are limited to available market and commodity combinations and the one to three months following the published data cutoff. The interval is a model estimate. Review empirical coverage before using it for planning.

## Local checks

From the v4 directory run pip install -r requirements.txt and python test_v4.py. Tests use mock cloud responses and synthetic inputs. They do not test live database permissions or model accuracy.
