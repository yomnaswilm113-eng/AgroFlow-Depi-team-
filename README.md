# AgroFlow — Smart Agriculture Data Platform

AgroFlow is a project prototype for ingesting and exploring irrigation, soil and weather time series. It includes a Streamlit dashboard, local CSV demo mode, optional MySQL analytics, an evaluated pump-state classifier, and a separate experimental next-hour weather/soil forecast.

> **Important scope:** the supplied data do not contain measured irrigation volume, crop-specific water demand, crop type, field irrigation schedule, or an independently verified irrigation-need label. Therefore, the pump classifier predicts the historical `pump_actual` label (ON/OFF), not how much water a crop needs. Its held-out performance is near chance and it must not control pumps. The weather archive model predicts one hour ahead in a historical archive; it is not a live forecast.

## Quick start

Use Python 3.10+ (tested with Python 3.12):

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Without database credentials, the dashboard automatically uses CSV files under `data_ingestion/data/raw/`. With database credentials in a project-root `.env`, it attempts the MySQL analytics views and falls back to local CSVs if the database is unavailable:

```dotenv
DB_USER=your_user
DB_PASSWORD=your_password
DB_HOST=localhost
DB_PORT=3306
DB_NAME=agroflow_db
```

Create database tables with `AgroFlow_MySQL_schema.sql`, ingest data using the scripts in `data_ingestion/`, and create daily views using `analytics_views.sql`. MySQL is optional; bundled CSV mode is the fastest demo path.

## ML training and test

Train/evaluate the pump classifier and independent weather/soil forecast model:

```bash
python ml/train_irrigation_model.py
python ml/weather_forecast.py
python ml/analyze_weather_importance.py
pytest -q
```

`ml/train_irrigation_model.py` predicts `pump_actual` (0 = OFF, 1 = ON), excludes historical `pump_predicted` and `predicted_confidence`, groups repeated timestamps before splitting, and excludes timestamp groups with conflicting labels rather than majority-voting. It compares a majority baseline/logistic regression/random forest/histogram gradient boosting using chronological 60/20/20 train/validation/test blocks, selects on validation only, and keeps the final block for evaluation. Cyclical hour, annual, and weekday features are derived from time. It writes `ml/artifacts/evaluation_report.json`, model comparison CSVs, per-class report, confusion matrix, conflict audit, EDA charts and a joblib artifact. Use the companion prediction script:

```bash
python ml/predict_irrigation.py --input '{"timestamp":"2024-12-31 23:00:00","soil_resistance":690,"temperature_C":31,"humidity_pct":45,"rain_flag":0}'
```

The weather forecast pipeline uses a separate Open-Meteo hourly archive covering Dakahlia, Gharbia and Kafr El-Sheikh from 2021-01-01 through 2025-12-31. For each location it predicts the next hour's air temperature, precipitation, ET₀ and 0–7 cm soil moisture from historical values available at the forecast origin, then evaluates against a later chronological holdout and persistence baselines. It writes metrics/report/model/preview assets under `ml/artifacts/weather_forecast/`. The dashboard’s “ML Intelligence” tab shows held-out metrics and allows a historical one-hour replay by location, date and origin hour. This is an archive demonstration, not a present-day forecast.

The deployment now selects each forecast target independently using only the earlier chronological validation segment. On the later holdout it uses ExtraTrees for temperature (MAE 0.344°C vs 1.124°C persistence) and ET₀ (MAE 0.01142 vs 0.05209 mm), and persistence for precipitation (MAE 0.00681 mm) and topsoil moisture (MAE 0.000648 m³/m³). Rain remains difficult: persistence has negative R² (-0.222) and wet-event F1 0.465 at a 0.1 mm threshold; these metrics do not establish operational rainfall skill. High R² on smooth variables does not prove agronomic forecast value. `python ml/analyze_weather_importance.py` writes target-wise sensitivity for the actual selected hybrid on a sample of the chronological test data; it is descriptive, not causal.

## Data quality and interpretation

- The pump-state dataset has 16,128 raw rows (8,210 OFF, 7,918 ON), 216 excess duplicate timestamp rows, and 122 conflicting timestamp pairs. Training aggregates the 94 duplicate groups with consistent labels using sensor medians and excludes all 244 rows from conflicting groups, leaving 15,790 unique, non-conflicting timestamp groups (8,026 OFF, 7,764 ON). The raw CSV is retained unchanged; see `ml/artifacts/conflicting_label_timestamps.csv` and the audit report.
- Available pump variables are `soil_resistance`, temperature, humidity and a binary rain flag. The dataset does not identify a farm/location or connect to the weather archive.
- The multi-location weather CSV contains 131,472 hourly location records, 43,824 per location, spanning 2021–2025. Its ingestion script retrieves the Open-Meteo Archive API; it is a gridded/archive product and must not be described as verified sensor readings from AgroFlow farms.
- The weather archive and pump labels are intentionally not joined: no shared location/field identity or overlapping documented sensor provenance establishes a valid match.
- Root-level yield/disease figures and analysis files are legacy report-review artifacts, not reproduced model training or evidence of this project's live ML performance. Do not present them as results generated by this code.

## Limitations and next steps for irrigation-volume recommendations

For a defensible estimate of irrigation requirement, collect a validated target such as measured application depth/volume or soil-water deficit, with field and timestamp IDs. Record crop type/growth stage, root-zone soil moisture, soil properties, irrigation schedule and forecast weather at decision time. Review and resolve conflicting pump labels with the data owner. Evaluate against future seasons and held-out farms. Then build a separately specified volume/need model, compare it to an explicit fixed-schedule baseline, quantify water use, and obtain agronomist review before any field use. No water-saving claim is supported by the current data.
