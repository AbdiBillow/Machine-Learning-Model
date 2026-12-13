# Somalia food price outlook · Version 4

[Open the V4 application](https://somalia-food-price-outlook-v4.streamlit.app/)

The Streamlit app serves published V4 forecasts. Admins can train in Pipeline or export data for Train_V4.ipynb in Colab. Only publish an archive you produced and reviewed. The app reads forecasts without executing uploaded models.

## First deployment

1. Use a dedicated Supabase project. Run setup.sql once in SQL Editor. The three PostgreSQL tables hold access levels, the archive index and publication history. The private somalia-v4 bucket holds files. Keep all tables and objects closed to anonymous and authenticated clients. Disable public signup in Supabase Auth.
2. In Authentication → Users create a confirmed administrator with a strong password. Copy the account UUID and run the commented insert at the bottom of setup.sql with that UUID. Never grant a role based only on an email address.
3. In Streamlit Community Cloud choose branch streamlit-v4 and path v4/app.py. Leave the main branch deployment unchanged. Under the V4 app settings → Secrets enter the project URL and current project keys below. Never commit the values to GitHub. Restrict repository write access and Streamlit management to trusted administrators.
   
       SUPABASE_URL = "https://PROJECT_REF.supabase.co"
       SUPABASE_ANON_KEY = "sb_publishable_..."
       SUPABASE_SERVICE_ROLE_KEY = "sb_secret_..."

4. Sign in and open Access. Create a User only after verifying the recipient and deliver the initial password securely. You can also assign an existing Supabase account, promote, demote or suspend another account. Suspension applies on the next server interaction. Manage password recovery in Supabase Auth. Sessions require a new login after token expiry.
5. Test a separate User login. Confirm only Forecasts appears. Check that the selected USD result matches the same row in future_forecasts.csv.

## Monthly updates in Streamlit

1. Choose **Update historical data** on the dashboard or sidebar. Download the CSV template. Use the WFP format including market IDs and local exchange observations, or select Verified USD for screened USD amounts. Upload monthly batches or corrected records. Review the preview and select **Save historical update**.
2. Choose **Upload external data** for rainfall, conflict, world prices or other external indicators. Use the template for that source. Supply actual availability dates to avoid using information before it was released. Use a consistent region, district and market scope per feature. Leave geography blank for global data. Select **Save external update**.
3. In **Pipeline → Preprocess**, choose batches and run preprocessing. Review the retained price count, screening audit and external coverage. Later files take precedence on matching keys. Earlier originals remain available in Data & models. The current upload alone does not change displayed forecasts.
4. **Train & tune** offers fast fitting or three parameter combinations per ML model. Choose two to five expanding time folds. The lowest pooled validation MAE wins per unit and horizon. A later block calibrates prediction intervals, followed by three held-out target months. The final model refits using all available targets. Groups with insufficient history are skipped.
5. Inspect the **Evaluation** table, fold results and comparison charts. **Visualize** displays historical trends, seasonality, distribution summaries and annual coverage. **Forecast & publish** lets you preview, download, archive or publish a release. Archive before closing the session to retain a run. **Data & models** can reactivate an archived release.
6. To use Colab instead, build the screened ZIP under **Data & models** and select **Download training ZIP**. Train_V4.ipynb expects the four source groups. Use **Upload → Model release** for the resulting ZIP. Standalone national FX files do not replace local market observations.

The initial historical view reconstructs the September–November 2026 estimates from the original four private batches. The app verifies 1,494 rows against a reference digest at display precision. A subsequently published release takes precedence. Keep the original batches. Historical forecasts are retrospective estimates.

## Tests

From v4 run python test_v4.py and python test_workflow.py. Tests use synthetic data and mock cloud responses.
