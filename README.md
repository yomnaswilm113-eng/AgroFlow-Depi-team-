# AgroFlow ML handoff

## Summary (read this first)

| Task | Deliverable | Result |
|---|---|---|
| Irrigation **requirement** (mm/day) | `ml/irrigation_requirement.py` (train + predict) | Test (2025) MAE **0.47 mm/day**, R² 0.89. Fixed schedule: MAE 2.09 mm, R² -0.16. |
| Pump ON/OFF classifier (secondary) | `ml/train_irrigation_model.py`, `ml/predict_irrigation.py` | Near chance (acc 0.513, AUC 0.506): the labels carry no learnable signal. |
| Next-hour weather/soil forecast | `ml/weather_forecast.py` | Temperature MAE 0.344 °C vs 1.124 persistence. Weak rain skill. |

The **primary model for the project's "irrigation requirement" objective is `irrigation_requirement.py`**. The pump classifier is kept as documented evidence that the Kaggle pump labels (likely synthetic) cannot support a decision rule.

## Primary model: next-day irrigation requirement (mm/day)

```bash
python ml/irrigation_requirement.py train
python ml/irrigation_requirement.py predict --from-dataset --location Dakahlia --date 2025-07-15
python ml/irrigation_requirement.py predict --input '{"location":"Dakahlia","date":"2025-07-15","days":[<7 daily records oldest-first with temp,rh,rain,et0,rad,wind,sm0,sm1,st0,st1>]}'
```

**Data:** `weather_soil_delta_multi.csv` (Open-Meteo archive, Dakahlia/Gharbia/KafrElSheikh, 2021-2025), aggregated to complete 24-hour days (5,475 daily rows). These are model-derived values, not farm sensors.

**Target (derived, not measured):** per location and day D
`need(D) = max(0, KC·ET0(D) − 0.8·rain(D)) + soil deficit`, where the deficit is `(P50 − SM(D−1)) × 70 mm` when 0-7 cm soil moisture on D−1 is below the location's train-period P25 (P25/P50 computed on training years only). `KC = 1.0` (reference crop), root layer 70 mm = the sensed layer. These are standard FAO-style assumptions that **an agronomist should calibrate for the chosen crop** (change `KC` etc. at the top of the script).

**Task:** forecast tomorrow's requirement from what is known today: yesterday's weather and soil, 3/7-day rolling means, season, location, soil deficit and yesterday's requirement. Tomorrow's ET0 and rain (which define the label) are *not* inputs.

**Split (chronological):** train 2021-2023, validation 2024 (model selection), test 2025 (untouched). Deployment model is refit on all data.

| Model | Val MAE | Test MAE (mm) | Test R² |
|---|---|---|---|
| Fixed schedule (train mean) | 1.89 | 2.09 | -0.16 |
| 7-day ET0 − rain rule | 1.04 | 1.41 | 0.41 |
| Persistence (yesterday's need) | 0.55 | 0.63 | 0.83 |
| **Ridge (selected on validation)** | **0.44** | **0.47** | **0.89** |
| Random forest | 0.60 | 0.73 | 0.80 |
| HistGradientBoosting | 0.59 | 0.69 | 0.82 |

**Water comparison on the 2025 test year (simulation):** need 6,698 mm total across 3 locations. The ML model applies 6,918 mm with 2.2% of demand unmet and 369 mm excess; a fixed 5.36 mm/day schedule applies 5,865 mm with 23.0% unmet and 709 mm excess. So the data-driven approach tracks demand much better and wastes about half the excess; it does **not** show absolute water saving, because the fixed schedule here under-irrigates. This is a per-day simulation without soil storage; real savings require a field trial.

**Honest caveats:** (1) the target is a deterministic function of weather/soil, so a high R² partly reflects that structure, not agronomic validation; (2) Ridge beating tree models shows the relationship is mostly linear; (3) `needs_irrigation` is a simple `≥ 1 mm` flag; (4) nothing here is verified against measured irrigation volumes.

Outputs: `ml/artifacts/irrigation_requirement/` (model, `evaluation_report.json`, validation/test comparison CSVs).

---

# Secondary models (pump classifier and weather forecast)

## Scope and target

This implementation trains a binary classifier for `pump_actual`: `0 = pump OFF`, `1 = pump ON`. The supplied labeled dataset contains no target for irrigation quantity, runtime, liters, or water depth, so this model **does not estimate irrigation volume**. Its output is only the likelihood of the historical pump state. Given the measured test results below, it should be treated as a modeling prototype and must not be used as an automatic irrigation controller or a reliable operational recommendation.

## Data exploration

The top-level `data_ingestion/data/raw/irrigation_labels.csv` contains 16,128 rows spanning 2023-01-04 through 2024-12-31, with 8,210 OFF and 7,918 ON raw records. There are 216 duplicate timestamp pairs: 94 have consistent labels and are collapsed to one row using median sensor values; 122 pairs have conflicting labels and both rows are excluded (244 rows), leaving 15,790 modeled timestamps (8,026 OFF / 7,764 ON). The raw CSV is unchanged. The sensor inputs are `soil_resistance`, `temperature_C`, `humidity_pct`, and `rain_flag`; cyclical hour, year-day and weekday terms are derived from `timestamp`.

The raw sensor features have near-zero linear association with `pump_actual` (see `artifacts/eda_summary.json`); exact-hour label agreement is only **51.2%** across 15,721 consecutive pairs. This indicates that labels may be noisy, simulated, driven by unprovided controller/field factors, or not reflect a learnable rule. A separate weather/soil dataset exists in the archive, but dates, coverage, and spatial/field identity do not provide a sound one-to-one join to the pump-labeled data; it is not joined into this model.

The labeled file also contains `pump_predicted` and `predicted_confidence`. Both are intentionally excluded because they appear to be prior model outputs and would leak a prediction into the model. Conflicting label groups are not majority-voted; the audit CSV lists each timestamp's labels and sensor ranges for data-owner review. The dashboard continues to show the supplied raw rows; conflict filtering applies only to ML training/evaluation.

## Train and compare

Install dependencies from the project root with `python -m pip install -r requirements.txt`, then run:

```bash
python -m pip install -r ml/requirements.txt
python ml/train_irrigation_model.py
```

After timestamp cleaning, the script divides **unique timestamps** into the first 60% for training, next 20% for validation/model selection, and final 20% for a held-out chronological test. It compares a majority baseline, logistic regression, random forest, and histogram gradient boosting. Validation `f1_on` (then balanced accuracy as tie-breaker) selects a candidate; the test period is not used for selection. A prior-hour pump-state persistence score is included as a context-only benchmark on exactly contiguous test rows, not as an inference feature. The selected estimator is refit on the cleaned rows for deployment, with a fixed seed and recorded scikit-learn version. Both dependency manifests pin NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, and joblib 1.4.2 to match the regenerated Joblib artifacts.

### Current evaluation result

On the held-out 2024-08-22 10:00 through 2024-12-31 23:00 interval, validation selected **Random Forest**. Its test accuracy is **0.513**, balanced accuracy **0.513**, ROC AUC **0.506**, and pump-ON F1 **0.528**. The majority baseline scored **0.503** accuracy / **0.500** balanced accuracy; prior-hour persistence scored **0.494** / **0.494**. The selected model remains near chance and does not support an irrigation decision rule. Data provenance and richer field/controller features are needed before meaningful predictive performance can be expected.

Metrics in the artifacts include accuracy, balanced accuracy, ON precision/recall/F1, ROC AUC, and Brier score. The validation and test tables include the baseline for comparison.

Outputs are written to `ml/artifacts/`:

- `evaluation_report.json`: data audit, date cutoffs, validation comparisons, held-out test scores and warnings
- `validation_model_comparison.csv`, `test_model_comparison.csv`: model comparison tables
- `confusion_matrix.csv` / `confusion_matrix.png`, `classification_report.json`: held-out error breakdown for the selected model
- `conflicting_label_timestamps.csv`: excluded timestamp groups with conflicting `pump_actual` labels and sensor ranges, for follow-up with the data owner
- `irrigation_model.joblib`: deployment pipeline (refit on all cleaned, non-conflicting timestamp groups)
- `eda_summary.json`, `label_balance.png`, `feature_target_correlation.png`: compact EDA artifacts

## Predict

After training, pass a JSON object containing the four sensor fields and a timestamp:

```bash
python ml/predict_irrigation.py --input '{"timestamp":"2024-12-31 23:00:00","soil_resistance":690,"temperature_C":31,"humidity_pct":45,"rain_flag":0}'
```

The script prints `PUMP_ON` or `PUMP_OFF`, the model probability, input-range warnings, and an explicit near-chance quality warning. It validates JSON shape, required fields, finite numbers, humidity/temperature bounds and binary `rain_flag`, and gives a concise CLI error for malformed input/artifacts. Values outside the training range are flagged. You can also provide a JSON file. Soil resistance remains in the source sensor's unstandardized units. Keep the model artifact and training data/model version together; scikit-learn artifacts should only be loaded from trusted sources.

## Separate weather and near-surface soil forecast

The pump-label data cannot be joined reliably to weather rows, so a distinct model is trained on `data_ingestion/data/raw/weather_soil_delta_multi.csv`, an Open-Meteo Archive API-derived dataset with 131,472 hourly values across Dakahlia, Gharbia and KafrElSheikh (2021–2025). These are model-derived archived values, not verified measurements from AgroFlow farm sensors.

```bash
python ml/weather_forecast.py --self-test
python ml/analyze_weather_importance.py
python ml/weather_forecast.py --predict-history data_ingestion/data/raw/weather_soil_delta_multi.csv --location Dakahlia
```

The model forecasts the next hour's air temperature, precipitation, ET₀ and 0–7 cm soil moisture. Its lags and rolling means are computed within each location; the target is the immediately following hour. A global time cutoff reserves the last 20% of unique timestamps for testing all locations together. HGB, ExtraTrees, persistence, and a 24-hour seasonal-naive comparator are reported. The actual deployment candidate is selected independently for each target using only validation-period MAE.

Validation selected ExtraTrees for temperature and ET₀, persistence for precipitation, and persistence for shallow soil moisture. On the later 2025 holdout, the deployed hybrid has MAE 0.344 °C for temperature (vs 1.124 °C persistence), 0.01142 mm for ET₀ (vs 0.05209 mm), 0.00681 mm for precipitation, and 0.000648 m³/m³ for soil moisture. The latter two exactly match persistence because persistence was selected on validation. Rain-event F1 is 0.465 at ≥0.1 mm, but precipitation R² is -0.222 and hourly wet events are rare; this remains weak rainfall skill, not a reliable forecast. The change avoids deploying a learned model where validation showed it was worse than persistence; it does not manufacture predictive skill or establish irrigation demand.

`ml/analyze_weather_importance.py` measures per-target permutation sensitivity for the deployed target-specific hybrid on a sample of the untouched later-time test period. The CSV reports how MAE changes when a feature is shuffled within location; this is descriptive model sensitivity, not causal attribution. Outputs are under `ml/artifacts/weather_forecast/` (`evaluation_report.json`, `model_comparison.csv`, `forecast_preview.csv`, `weather_forecast_model.joblib`, and permutation-importance CSV/PNG/JSON).

The Streamlit **ML Intelligence** tab shows pump per-class metrics and confusion matrix, the full weather baseline comparison, cases where persistence is better, feature sensitivity, and a one-hour historical replay by location/date/hour. Since the archive ends on 2025-12-31 and the environment date is later, the replay is not a current or live forecast.

## Limitations and next steps

(Pump-classifier notes below; the mm/day requirement model above addresses the missing volume target using a derived water-balance label.)

Before any real-field application, confirm label provenance and resolve excluded conflicting labels with the data owner; collect field/crop/soil profile/irrigation amounts and controller schedule; and validate on future seasons or a field-level holdout. For actual irrigation requirement (e.g. mm or liters), collect measured irrigation volumes or soil-water deficit and train a separately defined regression or agronomic decision-support model. Have an agronomist review any watering rule; never connect this classifier directly to pump actuation.
