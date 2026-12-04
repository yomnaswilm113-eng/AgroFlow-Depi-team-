# Data Sources

## 1. Open-Meteo Historical Weather API
- Link: https://open-meteo.com (archive-api.open-meteo.com/v1/archive)
- Location: Dakahlia, Nile Delta (lat 31.04, lon 31.38)
- Period: 2024-01-01 to 2025-12-31, hourly (17,544 rows)
- Collection method: Python script `ingest_weather.py`
- File: data/raw/weather_soil_delta.csv

| Column | Description | Unit |
|---|---|---|
| time | Timestamp (Africa/Cairo) | datetime |
| temperature_2m | Air temperature at 2m | °C |
| relative_humidity_2m | Relative humidity | % |
| precipitation | Rainfall | mm |
| et0_fao_evapotranspiration | Reference evapotranspiration | mm |
| soil_moisture_0_to_7cm | Soil moisture (0-7cm) | m³/m³ |
| soil_temperature_0_to_7cm | Soil temperature (0-7cm) | °C |

## 2. Smart Irrigation - S14 IoT Dataset (Kaggle)
- Link: https://www.kaggle.com/datasets/srishtiprogrammer/smart-irrigation-s14-iot-dataset
- Author: Srishti Programmer
- Period: 2023-2024, hourly (16,128 rows, 8 columns)
- Collection method: manual download, converted by `ingest_irrigation.py`
- File: data/raw/irrigation_labels.csv
- Note: no description on Kaggle; data appears synthetic/simulated.

| Column | Description | Unit |
|---|---|---|
| timestamp | Timestamp | datetime |
| soil_resistance | Soil resistance reading | raw sensor value |
| temperature_C | Air temperature | °C |
| humidity_pct | Air humidity | % |
| rain_flag | Rain detected | 0/1 |
| pump_actual | Pump on (target label) | 0/1 |
| pump_predicted | Prediction from another model (excluded from training) | 0/1 |
| predicted_confidence | Confidence of that prediction (excluded) | 0-1 |

## Verified quality caveats and model-training policy
- The Kaggle irrigation dataset has no confirmed farm/sensor provenance and is noted as likely synthetic/simulated; do not present it as verified farm telemetry.
- The raw file has 16,128 rows and 15,912 unique timestamps. It contains 216 duplicated timestamp pairs (216 excess rows): 94 pairs agree on `pump_actual`, while 122 pairs have conflicting `pump_actual` labels. The conflicting pairs also have different sensor values, so neither majority-voting nor retaining one arbitrary record is justified by the available provenance.
- Training collapses each same-label duplicate pair to one row using median sensor values. It excludes both records at every conflicting timestamp (244 rows total), without inventing a label. The resulting model dataset contains 15,790 unique timestamps; the raw CSV itself is not altered. Exact conflicting labels and sensor ranges are listed in `ml/artifacts/conflicting_label_timestamps.csv`.
- Irrigation row locations are unknown. The pump label and Open-Meteo archive have no verified shared field/location identity and should not be joined by timestamp alone.
- `soil_resistance` is a raw sensor-scale variable, not volumetric soil moisture; no crop type, soil profile, irrigation amount, or crop-water requirement label is included.

### 1b. Open-Meteo extended (multi-location)
- Locations: Dakahlia (31.04, 31.38), Gharbia (30.79, 31.00), Kafr El Sheikh (31.11, 30.94)
- Period: 2021-01-01 to 2025-12-31, hourly (131,472 rows, 14 columns)
- Script: ingest_weather_multi.py
- File: data/raw/weather_soil_delta_multi.csv
- Extra columns: location, latitude, longitude, shortwave_radiation (W/m2), wind_speed_10m (km/h), soil_moisture_7_to_28cm (m3/m3), soil_temperature_7_to_28cm (C)
