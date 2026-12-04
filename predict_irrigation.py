#!/usr/bin/env python3
"""Predict the historical pump-state likelihood from one sensor snapshot.

Example:
  python ml/predict_irrigation.py --input '{"timestamp":"2024-12-31 23:00:00","soil_resistance":690,"temperature_C":31,"humidity_pct":45,"rain_flag":0}'
This is a dataset-label classifier, not a water-volume or crop-need estimator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def make_features(payload: dict, base_features: list[str]) -> pd.DataFrame:
    if not isinstance(payload, dict):
        raise ValueError("Input JSON must be one object")
    required = [*base_features, "timestamp"]
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Missing required input fields: {', '.join(missing)}")
    ts = pd.to_datetime(payload["timestamp"], errors="coerce")
    if pd.isna(ts):
        raise ValueError("timestamp must be a parseable date/time, e.g. 2024-06-15 10:00:00")
    vals = {}
    for key in base_features:
        try:
            vals[key] = float(payload[key])
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{key} must be numeric") from None
        if not np.isfinite(vals[key]):
            raise ValueError(f"{key} must be finite")
    if vals.get("rain_flag") not in (0.0, 1.0):
        raise ValueError("rain_flag must be 0 (no rain) or 1 (rain)")
    if not 0.0 <= vals.get("humidity_pct", -1.0) <= 100.0:
        raise ValueError("humidity_pct must be between 0 and 100 percent")
    if not -90.0 <= vals.get("temperature_C", np.nan) <= 65.0:
        raise ValueError("temperature_C is outside the accepted broad physical range [-90, 65] °C")
    if vals.get("soil_resistance", -1.0) < 0:
        raise ValueError("soil_resistance must be non-negative")

    hour = ts.hour + ts.minute / 60
    day = ts.day_of_year - 1
    dow = ts.day_of_week
    vals.update({
        "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
        "dayofyear_sin": float(np.sin(2 * np.pi * day / 365.2425)),
        "dayofyear_cos": float(np.cos(2 * np.pi * day / 365.2425)),
        "dayofweek_sin": float(np.sin(2 * np.pi * dow / 7)),
        "dayofweek_cos": float(np.cos(2 * np.pi * dow / 7)),
    })
    return pd.DataFrame([vals])


def predict(payload: dict, model_path: Path) -> dict:
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {model_path}; train with ml/train_irrigation_model.py first")
    bundle = joblib.load(model_path)
    required_keys = {"model", "base_features", "features", "selected_model"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise ValueError("Invalid pump-model artifact: required metadata is missing")
    x = make_features(payload, list(bundle["base_features"]))
    try:
        model_x = x.reindex(columns=bundle["features"])
        probability = np.asarray(bundle["model"].predict_proba(model_x), dtype=float)
        classes = list(bundle["model"].classes_)
        p_on = float(probability[0, classes.index(1)]) if 1 in classes else 0.0
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Pump-model prediction failed: {exc}") from exc
    if not np.isfinite(p_on) or not 0.0 <= p_on <= 1.0:
        raise ValueError("Pump model returned an invalid ON probability")
    threshold = float(bundle.get("threshold", 0.5))
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Pump model artifact has an invalid decision threshold")
    is_on = p_on >= threshold

    warnings = []
    ranges = bundle.get("training_feature_ranges", {})
    for field in bundle["base_features"]:
        observed = ranges.get(field)
        if observed and (float(payload[field]) < observed["min"] or float(payload[field]) > observed["max"]):
            warnings.append(f"{field} is outside the training range; prediction may be extrapolative")
    return {
        "prediction": "PUMP_ON" if is_on else "PUMP_OFF",
        "pump_on_probability": round(p_on, 4),
        "threshold": threshold,
        "selected_model": bundle["selected_model"],
        "recommendation": (
            "The prototype classifier assigns the higher probability to the historical PUMP_ON label. Verify conditions independently; this is not an operating instruction."
            if is_on else
            "The prototype classifier assigns the higher probability to the historical PUMP_OFF label. Verify conditions independently; this is not an operating instruction."
        ),
        "scope_note": "Predicts pump_actual ON/OFF from this dataset only. It does not estimate crop water requirement, irrigation duration, liters, or millimeters, and it is not field-validated control advice.",
        "model_quality_warning": "Chronological holdout performance is near chance; do not rely on this output for pump control or agronomic decisions.",
        "input_warnings": warnings,
    }


def main():
    default_model = Path(__file__).resolve().parent / "artifacts/irrigation_model.joblib"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSON object string or path to a JSON file containing one object")
    parser.add_argument("--model", type=Path, default=default_model)
    args = parser.parse_args()
    try:
        if not args.model.is_file():
            raise FileNotFoundError(f"Model not found at {args.model}; run train_irrigation_model.py first")
        arg = args.input.strip()
        if arg.startswith("{"):
            payload = json.loads(arg)
        else:
            input_path = Path(arg)
            if not input_path.is_file():
                raise FileNotFoundError(f"Input file not found: {input_path}")
            payload = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Input JSON must be one object")
        print(json.dumps(predict(payload, args.model), indent=2))
    except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
