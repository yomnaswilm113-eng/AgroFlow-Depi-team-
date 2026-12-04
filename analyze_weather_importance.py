#!/usr/bin/env python3
"""Explain the selected weather model with test-set permutation importance.

This is a descriptive sensitivity analysis, not causal attribution. Features are
permuted within location (except the location label itself) on a fixed sample of
the chronological test tail; each target's delta MAE is reported separately.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

try:
    from ml.weather_forecast import (
        ARTIFACT_DIR, DATA_PATH, LOCATION, TARGETS, TIME,
        _make_supervised, _predict_from_bundle, _read_data,
    )
except ModuleNotFoundError:  # direct `python ml/analyze_weather_importance.py`
    from weather_forecast import (
        ARTIFACT_DIR, DATA_PATH, LOCATION, TARGETS, TIME,
        _make_supervised, _predict_from_bundle, _read_data,
    )


def run(sample_size: int = 1024, repeats: int = 3) -> tuple[pd.DataFrame, Path, Path]:
    model_path = ARTIFACT_DIR / "weather_forecast_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Train the forecast model first: {model_path}")
    bundle = joblib.load(model_path)
    df = _read_data(DATA_PATH)
    x, y, meta = _make_supervised(df)
    time_values = np.array(sorted(meta[TIME].unique()))
    test_start = pd.Timestamp(time_values[int(np.floor(len(time_values) * 0.8))])
    test_mask = meta[TIME] >= test_start
    test_indices = np.flatnonzero(test_mask.to_numpy())
    if not len(test_indices):
        raise ValueError("Chronological holdout is empty")
    # Evenly span the untouched test period rather than taking a contiguous slice.
    if len(test_indices) > sample_size:
        take = np.linspace(0, len(test_indices) - 1, sample_size, dtype=int)
        test_indices = test_indices[take]
    x_test = x.iloc[test_indices].reset_index(drop=True)
    y_test = y.iloc[test_indices].to_numpy(dtype=float)
    baseline_pred = _predict_from_bundle(bundle, x_test)
    baseline_mae = np.array([mean_absolute_error(y_test[:, j], baseline_pred[:, j]) for j in range(len(TARGETS))])
    rng = np.random.default_rng(2026)
    rows: list[dict] = []
    features = [c for c in x_test.columns if c != LOCATION] + [LOCATION]
    groups = x_test[LOCATION].astype(str)
    for feature in features:
        accumulated = np.zeros(len(TARGETS), dtype=float)
        for _ in range(repeats):
            permuted = x_test.copy()
            if feature == LOCATION:
                permuted[feature] = rng.permutation(permuted[feature].to_numpy())
            else:
                # Preserve between-location distributions while disrupting this feature's alignment.
                for _, indices in groups.groupby(groups).groups.items():
                    idx = np.asarray(list(indices), dtype=int)
                    permuted.loc[idx, feature] = rng.permutation(permuted.loc[idx, feature].to_numpy())
            pred = _predict_from_bundle(bundle, permuted)
            for j, target in enumerate(TARGETS):
                accumulated[j] += mean_absolute_error(y_test[:, j], pred[:, j])
        permuted_mae = accumulated / repeats
        for j, target in enumerate(TARGETS):
            delta = float(permuted_mae[j] - baseline_mae[j])
            relative = float(delta / baseline_mae[j] * 100) if baseline_mae[j] > 1e-12 else None
            rows.append({
                "feature": feature,
                "target": target,
                "baseline_mae": float(baseline_mae[j]),
                "permuted_mae": float(permuted_mae[j]),
                "mae_increase": delta,
                "relative_mae_increase_pct": relative,
                "sample_rows": int(len(test_indices)),
                "repeats": int(repeats),
                "test_period_start": test_start.isoformat(),
                "interpretation": "Positive MAE increase suggests predictive information on this sample; not causal importance.",
            })
    result = pd.DataFrame(rows)
    csv_path = ARTIFACT_DIR / "weather_permutation_importance.csv"
    result.to_csv(csv_path, index=False)

    agg = (result.groupby("feature", as_index=False)["relative_mae_increase_pct"]
           .mean().sort_values("relative_mae_increase_pct", ascending=False))
    top = agg.head(16).sort_values("relative_mae_increase_pct")
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in top["relative_mae_increase_pct"]]
    ax.barh(top["feature"], top["relative_mae_increase_pct"], color=colors)
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.set_xlabel("Mean relative MAE increase after permutation (%) across targets")
    ax.set_title("Weather model — test-sample permutation sensitivity\nWithin-location shuffles; descriptive, not causal")
    fig.tight_layout()
    png_path = ARTIFACT_DIR / "weather_permutation_importance.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    summary = {
        "model": "target-specific hybrid" if "target_model_names" in bundle else bundle["model_name"],
        "selected_model_by_target": bundle.get("target_model_names", {}),
        "data_source": "Open-Meteo Archive API-derived, model-based data; not confirmed farm sensor readings",
        "test_start": test_start.isoformat(),
        "test_sample_rows": int(len(test_indices)),
        "repeats": repeats,
        "permutation_method": "shuffle one feature at a time within location on held-out chronological test sample; shuffle location globally",
        "average_relative_mae_increase_top_features": agg.head(16).to_dict(orient="records"),
        "caveat": "Sensitivity results depend on correlated predictors and one test sample; they are not causal explanations or generalization guarantees.",
    }
    (ARTIFACT_DIR / "weather_permutation_importance.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {csv_path} and {png_path}; sample={len(test_indices)} rows, features={len(features)}, targets={len(TARGETS)}")
    return result, csv_path, png_path


if __name__ == "__main__":
    run()
