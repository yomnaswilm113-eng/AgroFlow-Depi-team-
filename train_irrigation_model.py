#!/usr/bin/env python3
"""Train and evaluate a leakage-aware pump-state classifier for AgroFlow.

Target: pump_actual (binary pump OFF/ON), not irrigation volume or water depth.
Duplicate timestamps are collapsed to one sensor-median row. If duplicate labels
conflict, the timestamp is excluded rather than assigned an invented consensus.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss,
    classification_report, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "pump_actual"
BASE_FEATURES = ["soil_resistance", "temperature_C", "humidity_pct", "rain_flag"]
TIME_FEATURES = ["hour_sin", "hour_cos", "dayofyear_sin", "dayofyear_cos", "dayofweek_sin", "dayofweek_cos"]
FEATURES = BASE_FEATURES + TIME_FEATURES
DROP_FROM_MODEL = {"pump_predicted", "predicted_confidence", TARGET}


def _timestamp_features(data: pd.DataFrame) -> pd.DataFrame:
    ts = data["timestamp"]
    hour = ts.dt.hour + ts.dt.minute / 60
    day = ts.dt.day_of_year - 1
    dow = ts.dt.day_of_week
    features = data[BASE_FEATURES].copy()
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["dayofyear_sin"] = np.sin(2 * np.pi * day / 365.2425)
    features["dayofyear_cos"] = np.cos(2 * np.pi * day / 365.2425)
    features["dayofweek_sin"] = np.sin(2 * np.pi * dow / 7)
    features["dayofweek_cos"] = np.cos(2 * np.pi * dow / 7)
    return features[FEATURES]


def load_and_prepare(path: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict, pd.DataFrame]:
    raw = pd.read_csv(path)
    rows_input = len(raw)
    needed = {"timestamp", TARGET, *BASE_FEATURES}
    missing = sorted(needed - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
    for col in BASE_FEATURES + [TARGET]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    valid = raw["timestamp"].notna() & raw[BASE_FEATURES + [TARGET]].notna().all(axis=1) & raw[TARGET].isin([0, 1])
    data = raw.loc[valid, ["timestamp", *BASE_FEATURES, TARGET]].copy()
    data[TARGET] = data[TARGET].astype(int)
    data = data.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    if data.empty:
        raise ValueError("No valid timestamp, sensor, and binary pump_actual rows remain")

    grouped = data.groupby("timestamp", sort=True)
    group_sizes = grouped.size()
    label_counts = grouped[TARGET].nunique()
    conflicts = label_counts[label_counts > 1].index
    duplicate_groups = group_sizes[group_sizes > 1].index
    clean = grouped[BASE_FEATURES].median().join(grouped[TARGET].first().rename(TARGET))
    clean.loc[conflicts, TARGET] = np.nan
    clean = clean.dropna(subset=[TARGET]).reset_index()
    clean[TARGET] = clean[TARGET].astype(int)

    conflict_rows = []
    for ts in conflicts:
        part = grouped.get_group(ts)
        row = {
            "timestamp": pd.Timestamp(ts).isoformat(),
            "rows_at_timestamp": int(len(part)),
            "pump_actual_values": ",".join(map(str, sorted(part[TARGET].unique().astype(int)))),
            "label_row_counts": json.dumps({str(int(k)): int(v) for k, v in part[TARGET].value_counts().sort_index().items()}),
        }
        for col in BASE_FEATURES:
            row[f"{col}_min"] = float(part[col].min())
            row[f"{col}_max"] = float(part[col].max())
        conflict_rows.append(row)
    conflict_columns = ["timestamp", "rows_at_timestamp", "pump_actual_values", "label_row_counts"] + [
        f"{col}_{bound}" for col in BASE_FEATURES for bound in ("min", "max")
    ]
    conflict_frame = pd.DataFrame(conflict_rows, columns=conflict_columns)

    X = _timestamp_features(clean)
    y = clean[TARGET].astype(int)
    timestamps = clean["timestamp"]
    audit = {
        "rows_input": int(rows_input),
        "rows_valid_before_timestamp_grouping": int(len(data)),
        "rows_dropped_missing_invalid_timestamp_sensor_or_label": int(rows_input - len(data)),
        "unique_timestamps_before_conflict_resolution": int(data["timestamp"].nunique()),
        "rows_on_duplicate_timestamps": int(data["timestamp"].duplicated(keep=False).sum()),
        "duplicate_timestamp_excess_rows": int(data["timestamp"].duplicated().sum()),
        "duplicate_timestamp_groups": int(len(duplicate_groups)),
        "duplicate_groups_with_consistent_labels": int(((group_sizes > 1) & (label_counts == 1)).sum()),
        "timestamps_with_conflicting_labels": int(len(conflicts)),
        "conflicting_timestamp_groups_excluded": int(len(conflicts)),
        "conflicting_rows_excluded_from_model": int(group_sizes.reindex(conflicts).sum()) if len(conflicts) else 0,
        "rows_modelled_after_grouping_and_conflict_exclusion": int(len(clean)),
        "unique_timestamps_modelled": int(timestamps.nunique()),
        "class_counts": {str(int(k)): int(v) for k, v in y.value_counts().sort_index().items()},
        "positive_rate": float(y.mean()),
        "start": timestamps.min().isoformat(),
        "end": timestamps.max().isoformat(),
        "target": TARGET,
        "duplicate_policy": "Median of sensor inputs for repeated timestamps with identical labels; exclude the entire timestamp group when pump_actual labels conflict.",
        "excluded_columns": sorted(DROP_FROM_MODEL),
    }
    return X, y, timestamps, audit, conflict_frame


def metrics(y_true, y_pred, p1) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_on": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_on": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_on": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, p1)),
    }
    out["roc_auc"] = float(roc_auc_score(y_true, p1)) if len(np.unique(y_true)) == 2 else None
    return out


def models(seed: int):
    return {
        "majority_baseline": Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", DummyClassifier(strategy="most_frequent"))]),
        "logistic_regression": Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", LogisticRegression(max_iter=2000, random_state=seed))]),
        "random_forest": Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt", class_weight="balanced_subsample", random_state=seed, n_jobs=-1))]),
        "hist_gradient_boosting": Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, l2_regularization=1.0, random_state=seed))]),
    }


def score_model(estimator, X, y):
    pred = estimator.predict(X).astype(int)
    probability = estimator.predict_proba(X)
    classes = list(estimator.classes_)
    p1 = probability[:, classes.index(1)] if 1 in classes else np.zeros(len(X), dtype=float)
    return metrics(y, pred, p1)


def _score_prior_hour_baseline(clean: pd.DataFrame, test_mask: np.ndarray) -> tuple[dict | None, int]:
    by_time = clean.set_index("timestamp")[TARGET]
    prior_times = clean["timestamp"] - pd.Timedelta(hours=1)
    prior = by_time.reindex(pd.DatetimeIndex(prior_times)).to_numpy(dtype=float)
    valid = np.asarray(test_mask, dtype=bool) & np.isfinite(prior)
    if not valid.any():
        return None, 0
    y_true = clean.loc[valid, TARGET].to_numpy(dtype=int)
    y_prior = prior[valid].astype(int)
    return metrics(y_true, y_prior, y_prior.astype(float)), int(valid.sum())


def run(data_path: Path, out_dir: Path, seed: int = 42):
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y, timestamps, audit, conflict_frame = load_and_prepare(data_path)
    clean = pd.DataFrame({"timestamp": timestamps, TARGET: y})
    unique_times = np.array(sorted(timestamps.unique()))
    if len(unique_times) < 10:
        raise ValueError("Need at least 10 unique timestamps for chronological validation.")
    cut1, cut2 = int(len(unique_times) * 0.60), int(len(unique_times) * 0.80)
    t_train, t_val, t_test = unique_times[:cut1], unique_times[cut1:cut2], unique_times[cut2:]
    train_mask = timestamps.isin(t_train).to_numpy()
    val_mask = timestamps.isin(t_val).to_numpy()
    test_mask = timestamps.isin(t_test).to_numpy()
    audit["split"] = {
        "method": "unique timestamps sorted chronologically after conflict exclusion; each timestamp is one row and belongs to exactly one partition",
        "train": {"rows": int(train_mask.sum()), "start": pd.Timestamp(t_train[0]).isoformat(), "end": pd.Timestamp(t_train[-1]).isoformat()},
        "validation": {"rows": int(val_mask.sum()), "start": pd.Timestamp(t_val[0]).isoformat(), "end": pd.Timestamp(t_val[-1]).isoformat()},
        "test": {"rows": int(test_mask.sum()), "start": pd.Timestamp(t_test[0]).isoformat(), "end": pd.Timestamp(t_test[-1]).isoformat()},
    }
    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_val, y_val = X.loc[val_mask], y.loc[val_mask]
    X_fit, y_fit = X.loc[train_mask | val_mask], y.loc[train_mask | val_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]

    selection = {}
    fitted = {}
    for name, estimator in models(seed).items():
        estimator.fit(X_train, y_train)
        selection[name] = score_model(estimator, X_val, y_val)
        estimator.fit(X_fit, y_fit)
        fitted[name] = estimator
    chosen = max(selection, key=lambda n: (selection[n]["f1_on"], selection[n]["balanced_accuracy"]))
    test_scores = {name: score_model(estimator, X_test, y_test) for name, estimator in fitted.items()}
    prior_score, prior_n = _score_prior_hour_baseline(clean, test_mask)
    if prior_score is not None:
        test_scores["prior_hour_persistence_context_baseline"] = prior_score
    selected_test_prediction = fitted[chosen].predict(X_test).astype(int)
    selected_confusion = confusion_matrix(y_test, selected_test_prediction, labels=[0, 1])
    selected_classification = classification_report(
        y_test, selected_test_prediction, labels=[0, 1],
        target_names=["pump_off", "pump_on"], output_dict=True, zero_division=0,
    )

    deploy_model = models(seed)[chosen]
    deploy_model.fit(X, y)
    ranges = {col: {"min": float(X[col].min()), "max": float(X[col].max())} for col in BASE_FEATURES}
    bundle = {
        "model": deploy_model, "features": FEATURES, "base_features": BASE_FEATURES,
        "target": TARGET, "threshold": 0.5, "selected_model": chosen,
        "training_rows": int(len(X)), "training_range": [timestamps.min().isoformat(), timestamps.max().isoformat()],
        "training_feature_ranges": ranges, "sklearn_version": sklearn.__version__,
        "interpretation": "Probability of pump_actual=1 in this dataset; not liters/mm of water need.",
        "data_cleaning_policy": audit["duplicate_policy"],
    }
    joblib.dump(bundle, out_dir / "irrigation_model.joblib")

    report = {
        "dataset_audit": audit,
        "scikit_learn_version": sklearn.__version__,
        "features_used": FEATURES,
        "target_definition": "pump_actual (0=OFF, 1=ON)",
        "validation_metrics_for_model_selection": selection,
        "model_selection_rule": "Highest validation pump-ON F1, then highest validation balanced accuracy; no test scores used for selection.",
        "selected_model_by_validation_f1_then_balanced_accuracy": chosen,
        "held_out_test_metrics": test_scores,
        "prior_hour_baseline_note": f"Context-only comparator: predicts the exact prior-hour pump_actual when that non-conflicting timestamp is present; scored on {prior_n} contiguous test rows. It is not a model input to the single-snapshot prediction CLI.",
        "final_deployment_artifact": "irrigation_model.joblib (selected estimator refit on cleaned non-conflicting rows)",
        "leakage_controls": ["pump_predicted and predicted_confidence are excluded", "duplicate timestamps are resolved before splitting", "conflicting-label timestamp groups are excluded, not majority-voted", "all partitions are strictly chronological", "test period is used only for final evaluation"],
        "warning": "The tested pump classifiers remain close to chance and sensor/time inputs show little association with pump_actual. Labels may be noisy, simulated, or driven by unprovided controller/field conditions. This model is not a calibrated water-volume prescription or field-validated controller.",
    }
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pd.DataFrame([{"model": name, **scores} for name, scores in test_scores.items()]).to_csv(out_dir / "test_model_comparison.csv", index=False)
    pd.DataFrame([{"model": name, **scores} for name, scores in selection.items()]).to_csv(out_dir / "validation_model_comparison.csv", index=False)
    pd.DataFrame(selected_confusion, index=["actual_off", "actual_on"], columns=["predicted_off", "predicted_on"]).to_csv(out_dir / "confusion_matrix.csv")
    (out_dir / "classification_report.json").write_text(json.dumps(selected_classification, indent=2) + "\n")
    conflict_frame.to_csv(out_dir / "conflicting_label_timestamps.csv", index=False)

    adjacent = timestamps.diff().eq(pd.Timedelta(hours=1)).to_numpy()
    label_values = y.to_numpy(dtype=int)
    eda = {
        "rows_modelled": int(len(X)), "raw_rows": int(audit["rows_input"]),
        "features": FEATURES, "base_sensor_features": BASE_FEATURES,
        "numeric_summary": X[BASE_FEATURES].describe().round(4).to_dict(),
        "feature_correlation_with_pump_actual": {k: float(v) for k, v in pd.concat([X[BASE_FEATURES], y.rename(TARGET)], axis=1).corr()[TARGET].drop(TARGET).items()},
        "duplicate_resolution": audit["duplicate_policy"],
        "adjacent_exact_hour_label_agreement": float(np.mean(label_values[1:][adjacent[1:]] == label_values[:-1][adjacent[1:]])) if adjacent[1:].any() else None,
        "adjacent_exact_hour_pairs": int(adjacent.sum()),
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(eda, indent=2, allow_nan=False) + "\n")
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6, 4))
    y.value_counts().sort_index().reindex([0, 1], fill_value=0).plot(kind="bar", ax=ax, color=["#6096ba", "#2a9d8f"])
    ax.set_xticks([0, 1], ["Pump OFF (0)", "Pump ON (1)"])
    ax.set_ylabel("Timestamp groups")
    ax.set_title("Pump-state label balance after conflict exclusion")
    fig.tight_layout()
    fig.savefig(out_dir / "label_balance.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    corr = pd.concat([X[BASE_FEATURES], y.rename(TARGET)], axis=1).corr()
    sns.heatmap(corr, annot=True, cmap="vlag", center=0, fmt=".2f", ax=ax)
    ax.set_title("Sensor features vs pump label (Pearson r)")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_target_correlation.png", dpi=150)
    plt.close(fig)
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(selected_confusion, display_labels=["Pump OFF", "Pump ON"]).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Held-out test confusion matrix — {chosen}")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(json.dumps({"selected_model": chosen, "test_metrics": test_scores[chosen], "prior_hour_persistence_baseline": prior_score, "confusion_matrix": selected_confusion.tolist(), "audit": audit, "outputs": str(out_dir)}, indent=2))


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data_ingestion/data/raw/irrigation_labels.csv", help="CSV containing sensor inputs and pump_actual")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.data, args.out, args.seed)


if __name__ == "__main__":
    main()
