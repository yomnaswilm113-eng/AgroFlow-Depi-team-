from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_local_csv_adapter_matches_expected_dashboard_contract():
    from ml.dashboard_data import load_local_dashboard_data

    irrigation, weather = load_local_dashboard_data(PROJECT_ROOT)
    assert {"reading_date", "total_readings", "avg_soil_resistance", "pump_on_count"}.issubset(irrigation)
    assert {"reading_date", "location_name", "avg_temperature", "total_precipitation", "total_et0_mm", "avg_soil_moisture"}.issubset(weather)
    raw_irrigation = pd.read_csv(PROJECT_ROOT / "data_ingestion/data/raw/irrigation_labels.csv")
    raw_weather = pd.read_csv(PROJECT_ROOT / "data_ingestion/data/raw/weather_soil_delta_multi.csv")
    assert irrigation["total_readings"].sum() == len(raw_irrigation)
    assert weather["total_readings"].sum() == len(raw_weather)
    assert weather["location_name"].nunique() == 3
    assert not irrigation["reading_date"].isna().any()


def test_pump_model_artifact_report_and_classification_outputs():
    from ml.predict_irrigation import make_features, predict

    artifact_dir = PROJECT_ROOT / "ml/artifacts"
    bundle = joblib.load(artifact_dir / "irrigation_model.joblib")
    report = json.loads((artifact_dir / "evaluation_report.json").read_text())
    matrix = pd.read_csv(artifact_dir / "confusion_matrix.csv", index_col=0)
    class_report = json.loads((artifact_dir / "classification_report.json").read_text())
    assert bundle["target"] == "pump_actual"
    assert bundle["sklearn_version"] == report["scikit_learn_version"] == sklearn.__version__
    assert report["dataset_audit"]["timestamps_with_conflicting_labels"] == 122
    assert report["dataset_audit"]["conflicting_timestamp_groups_excluded"] == 122
    assert report["dataset_audit"]["conflicting_rows_excluded_from_model"] == 244
    assert report["dataset_audit"]["rows_modelled_after_grouping_and_conflict_exclusion"] == 15790
    assert report["dataset_audit"]["unique_timestamps_modelled"] == report["dataset_audit"]["rows_modelled_after_grouping_and_conflict_exclusion"]
    assert matrix.to_numpy().sum() == report["dataset_audit"]["split"]["test"]["rows"]
    assert "pump_off" in class_report and "pump_on" in class_report
    assert "prior_hour_persistence_context_baseline" in report["held_out_test_metrics"]
    assert "pump_predicted" in report["dataset_audit"]["excluded_columns"]
    result = predict({
        "timestamp": "2024-12-31 23:00:00",
        "soil_resistance": 690,
        "temperature_C": 31,
        "humidity_pct": 45,
        "rain_flag": 0,
    }, artifact_dir / "irrigation_model.joblib")
    assert result["prediction"] in {"PUMP_ON", "PUMP_OFF"}
    assert 0 <= result["pump_on_probability"] <= 1
    assert "not estimate" in result["scope_note"]
    assert "near chance" in result["model_quality_warning"]
    with pytest.raises(ValueError, match="humidity_pct"):
        make_features({"timestamp": "2024-01-01", "soil_resistance": 500, "temperature_C": 20, "humidity_pct": 101, "rain_flag": 0}, bundle["base_features"])
    with pytest.raises(ValueError, match="rain_flag"):
        make_features({"timestamp": "2024-01-01", "soil_resistance": 500, "temperature_C": 20, "humidity_pct": 50, "rain_flag": 2}, bundle["base_features"])


def test_weather_forecast_artifact_prediction_and_metrics():
    from ml.weather_forecast import predict_next_hour

    artifact_dir = PROJECT_ROOT / "ml/artifacts/weather_forecast"
    model_path = artifact_dir / "weather_forecast_model.joblib"
    metrics_path = artifact_dir / "model_comparison.csv"
    report_path = artifact_dir / "evaluation_report.json"
    assert model_path.exists() and metrics_path.exists() and report_path.exists()
    metrics = pd.read_csv(metrics_path)
    required = {"model", "target", "mae", "rmse", "r2"}
    assert required.issubset(metrics.columns)
    report = json.loads(report_path.read_text())
    bundle = joblib.load(model_path)
    assert bundle["scikit_learn_version"] == report["scikit_learn_version"] == sklearn.__version__
    assert report["selected_deployment_model"] in report["test_metrics"]
    assert "persistence" in report["test_metrics"]
    assert report["selected_model_by_target"]["precipitation"] == "persistence"
    assert report["selected_model_by_target"]["soil_moisture_0_to_7cm"] == "persistence"
    assert report["test_metrics"]["target_specific_hybrid"]["precipitation"]["mae"] == report["test_metrics"]["persistence"]["precipitation"]["mae"]
    assert report["test_metrics"]["target_specific_hybrid"]["soil_moisture_0_to_7cm"]["mae"] == report["test_metrics"]["persistence"]["soil_moisture_0_to_7cm"]["mae"]
    for row in metrics.itertuples(index=False):
        reported = report["test_metrics"][row.model][row.target]
        for metric_name in ("mae", "rmse", "r2"):
            assert np.isclose(getattr(row, metric_name), reported[metric_name], rtol=1e-10, atol=1e-12)
    importance = pd.read_csv(artifact_dir / "weather_permutation_importance.csv")
    assert {"feature", "target", "mae_increase", "relative_mae_increase_pct"}.issubset(importance.columns)
    assert (artifact_dir / "weather_permutation_importance.png").exists()
    raw = pd.read_csv(PROJECT_ROOT / "data_ingestion/data/raw/weather_soil_delta_multi.csv", parse_dates=["time"])
    history = raw[raw["location"] == "Dakahlia"].sort_values("time").tail(400)
    forecast = predict_next_hour(history, model_path=model_path)
    assert forecast["location"] == "Dakahlia"
    assert pd.Timestamp(forecast["forecast_time"]) == history["time"].max() + pd.Timedelta(hours=1)
    assert np.isclose(forecast["precipitation"], history.iloc[-1]["precipitation"])
    assert np.isclose(forecast["soil_moisture_0_to_7cm"], history.iloc[-1]["soil_moisture_0_to_7cm"])
    for target in ["temperature_2m", "precipitation", "et0_fao_evapotranspiration", "soil_moisture_0_to_7cm"]:
        assert np.isfinite(forecast[target])
    assert forecast["precipitation"] >= 0
    assert forecast["et0_fao_evapotranspiration"] >= 0
    assert 0 <= forecast["soil_moisture_0_to_7cm"] <= 1
