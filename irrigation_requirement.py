#!/usr/bin/env python3
"""Irrigation REQUIREMENT (mm/day) regression for AgroFlow.

Target (agronomic water balance, computed per location per day D):
    ETc      = KC * ET0(D)                       crop water demand
    eff_rain = RAIN_EFF * rain(D)                effective rainfall
    deficit  = max(0, SM_REFILL - SM(D-1)) * ROOT_ZONE_MM   only if SM(D-1) < SM_TRIGGER
    need(D)  = max(0, ETc - eff_rain) + deficit   [mm/day]
SM_TRIGGER / SM_REFILL are the train-period 25th / 50th percentile of 0-7 cm soil
moisture of each location (no test leakage).

IMPORTANT: this target is DERIVED from Open-Meteo model data using standard FAO-style
assumptions, not a measured irrigation volume. KC, RAIN_EFF and ROOT_ZONE_MM are
documented assumptions to be calibrated by an agronomist for the chosen crop.

The ML task is therefore to FORECAST tomorrow's requirement from information known
today (yesterday's weather/soil, 3/7-day rolling means, season, location); tomorrow's
ET0/rain, which define the label, are NOT inputs.

Usage (from repo root):
    python ml/irrigation_requirement.py train
    python ml/irrigation_requirement.py predict --input '{"location":"Dakahlia","date":"2025-07-15","days":[ ...>=7 daily dicts... ]}'
    python ml/irrigation_requirement.py predict --from-dataset --location Dakahlia --date 2025-07-15
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_ingestion/data/raw/weather_soil_delta_multi.csv"
OUT = ROOT / "ml/artifacts/irrigation_requirement"
MODEL_PATH = OUT / "irrigation_requirement_model.joblib"

KC = 1.0            # crop coefficient (1.0 = reference crop; replace with crop-stage Kc)
RAIN_EFF = 0.8      # fraction of rain that is effective
ROOT_ZONE_MM = 70   # depth of the sensed 0-7 cm layer (mm) used to convert moisture deficit to mm
SEED = 42
TRAIN_END, VAL_END = "2023-12-31", "2024-12-31"   # test = 2025

DAILY_COLS = ["temp", "rh", "rain", "et0", "rad", "wind", "sm0", "sm1", "st0", "st1"]
NUM = ["temp", "rh", "rain", "et0", "rad", "wind", "sm0", "sm1", "st0", "st1",
       "et0_m3", "et0_m7", "rain_m3", "rain_m7", "temp_m3", "temp_m7", "sm0_m3",
       "doy_sin", "doy_cos", "deficit_mm", "prev_need_mm"]
CAT = ["location"]


def daily_from_hourly(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["date"] = df["time"].dt.floor("D")
    g = df.groupby(["location", "date"])
    d = g.agg(temp=("temperature_2m", "mean"), rh=("relative_humidity_2m", "mean"),
              rain=("precipitation", "sum"), et0=("et0_fao_evapotranspiration", "sum"),
              rad=("shortwave_radiation", "mean"), wind=("wind_speed_10m", "mean"),
              sm0=("soil_moisture_0_to_7cm", "mean"), sm1=("soil_moisture_7_to_28cm", "mean"),
              st0=("soil_temperature_0_to_7cm", "mean"), st1=("soil_temperature_7_to_28cm", "mean"),
              n=("time", "count")).reset_index()
    return d[d["n"] == 24].drop(columns="n").sort_values(["location", "date"]).reset_index(drop=True)


def feature_row(hist: pd.DataFrame, target_date: pd.Timestamp, location: str, thr: dict) -> dict:
    """hist: daily rows (DAILY_COLS) for the 7 days BEFORE target_date, ascending."""
    h = hist.tail(7)
    last = h.iloc[-1]
    doy = target_date.dayofyear
    f = {c: float(last[c]) for c in DAILY_COLS}
    f.update(et0_m3=h["et0"].tail(3).mean(), et0_m7=h["et0"].mean(),
             rain_m3=h["rain"].tail(3).mean(), rain_m7=h["rain"].mean(),
             temp_m3=h["temp"].tail(3).mean(), temp_m7=h["temp"].mean(),
             sm0_m3=h["sm0"].tail(3).mean(),
             doy_sin=np.sin(2 * np.pi * doy / 365.25), doy_cos=np.cos(2 * np.pi * doy / 365.25),
             location=location)
    t = thr[location]
    f["deficit_mm"] = float(max(0.0, (t["refill"] - last["sm0"]) * ROOT_ZONE_MM) if last["sm0"] < t["trigger"] else 0.0)
    f["prev_need_mm"] = float(requirement(last["et0"], last["rain"], h.iloc[-2]["sm0"], t["trigger"], t["refill"]))
    return f


def requirement(et0, rain, sm_prev, trigger, refill):
    etc = KC * et0
    base = np.maximum(0.0, etc - RAIN_EFF * rain)
    deficit = np.where(sm_prev < trigger, (refill - sm_prev) * ROOT_ZONE_MM, 0.0)
    return base + np.maximum(0.0, deficit)


def build_table(daily: pd.DataFrame):
    train_mask = daily["date"] <= TRAIN_END
    thr = (daily[train_mask].groupby("location")["sm0"]
           .agg(trigger=lambda s: s.quantile(.25), refill=lambda s: s.quantile(.50)))
    thr_d = thr.to_dict("index")
    rows = []
    for loc, g in daily.groupby("location"):
        g = g.sort_values("date").reset_index(drop=True)
        dates = g["date"].values
        for i in range(7, len(g)):
            # require consecutive days
            if (dates[i] - dates[i - 7]) != np.timedelta64(7, "D"):
                continue
            tgt = g.iloc[i]
            prev = g.iloc[i - 7:i]
            f = feature_row(prev, tgt["date"], loc, thr_d)
            t = thr.loc[loc]
            f["need_mm"] = float(requirement(tgt["et0"], tgt["rain"], prev.iloc[-1]["sm0"],
                                            t["trigger"], t["refill"]))
            f["date"] = tgt["date"]
            rows.append(f)
    return pd.DataFrame(rows), thr


def make_models():
    def pre(scale):
        return ColumnTransformer([("n", StandardScaler() if scale else "passthrough", NUM),
                                  ("c", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return {
        "ridge": Pipeline([("p", pre(True)), ("m", Ridge(alpha=1.0))]),
        "random_forest": Pipeline([("p", pre(False)), ("m", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=SEED))]),
        "hist_gradient_boosting": Pipeline([("p", pre(False)), ("m", HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=SEED))]),
    }


def metrics(y, p):
    return {"mae_mm": float(mean_absolute_error(y, p)),
            "rmse_mm": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p))}


def water_sim(need, applied):
    need, applied = np.asarray(need), np.asarray(applied)
    return {"total_need_mm": float(need.sum()), "total_applied_mm": float(applied.sum()),
            "excess_mm": float(np.maximum(0, applied - need).sum()),
            "unmet_mm": float(np.maximum(0, need - applied).sum()),
            "unmet_pct_of_need": float(100 * np.maximum(0, need - applied).sum() / max(need.sum(), 1e-9))}


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    daily = daily_from_hourly(pd.read_csv(DATA))
    tab, thr = build_table(daily)
    tr = tab[tab["date"] <= TRAIN_END]
    va = tab[(tab["date"] > TRAIN_END) & (tab["date"] <= VAL_END)]
    te = tab[tab["date"] > VAL_END]
    X = NUM + CAT
    # baselines
    base = {
        "persistence_prev_day_need": lambda d: d["prev_need_mm"].values,
        "fixed_schedule_train_mean": lambda d: np.full(len(d), tr["need_mm"].mean()),
        "recent_7day_mean_et0_minus_rain": lambda d: np.maximum(0, KC * d["et0_m7"] * 1.0 - RAIN_EFF * d["rain_m7"]).values,
    }
    val_rows, test_rows, fitted = [], [], {}
    for name, f in base.items():
        val_rows.append({"model": name, **metrics(va["need_mm"], f(va))})
        test_rows.append({"model": name, **metrics(te["need_mm"], f(te))})
    for name, m in make_models().items():
        m.fit(tr[X], tr["need_mm"])
        fitted[name] = m
        val_rows.append({"model": name, **metrics(va["need_mm"], m.predict(va[X]))})
        test_rows.append({"model": name, **metrics(te["need_mm"], m.predict(te[X]))})
    val_df, test_df = pd.DataFrame(val_rows), pd.DataFrame(test_rows)
    ml_val = val_df[val_df["model"].isin(fitted)]
    best = ml_val.sort_values("mae_mm").iloc[0]["model"]          # chosen on validation only
    pred_te = np.clip(fitted[best].predict(te[X]), 0, None)
    # fixed-schedule vs model water simulation on the 2025 test year
    fixed_mm = float(pd.concat([tr, va])["need_mm"].mean())
    sim = {"selected_model": water_sim(te["need_mm"], pred_te),
           "fixed_schedule": {"mm_per_day": fixed_mm, **water_sim(te["need_mm"], np.full(len(te), fixed_mm))}}
    # deployment refit on all rows
    final = make_models()[best].fit(tab[X], tab["need_mm"])
    joblib.dump({"model": final, "features": X, "kc": KC, "rain_eff": RAIN_EFF,
                 "root_zone_mm": ROOT_ZONE_MM, "thresholds": thr.to_dict("index"),
                 "sklearn_version": sklearn.__version__, "model_name": best,
                 "trained_through": str(tab["date"].max().date())}, MODEL_PATH)
    val_df.to_csv(OUT / "validation_model_comparison.csv", index=False)
    test_df.to_csv(OUT / "test_model_comparison.csv", index=False)
    report = {"target": "next-day irrigation requirement, mm/day (derived water balance)",
              "assumptions": {"KC": KC, "RAIN_EFF": RAIN_EFF, "ROOT_ZONE_MM": ROOT_ZONE_MM,
                              "soil_thresholds_by_location": thr.to_dict("index")},
              "splits": {"train": [str(tr.date.min().date()), str(tr.date.max().date()), len(tr)],
                         "validation": [str(va.date.min().date()), str(va.date.max().date()), len(va)],
                         "test": [str(te.date.min().date()), str(te.date.max().date()), len(te)]},
              "selected_model": best, "validation": val_rows, "test": test_rows,
              "water_simulation_test_year": sim,
              "caveats": ["Target is derived from model-based Open-Meteo data, not measured irrigation.",
                          "Water simulation is per-day and ignores soil storage; it is a simulation, not a field trial.",
                          "KC / root-zone depth must be calibrated for the chosen crop."]}
    (OUT / "evaluation_report.json").write_text(json.dumps(report, indent=2))
    print(val_df.round(4).to_string(index=False)); print(); print(test_df.round(4).to_string(index=False))
    print("\nselected:", best); print(json.dumps(sim, indent=2))


def predict(args):
    art = joblib.load(MODEL_PATH)
    if args.from_dataset:
        daily = daily_from_hourly(pd.read_csv(DATA))
        date = pd.Timestamp(args.date)
        g = daily[(daily["location"] == args.location) & (daily["date"] < date)].tail(7)
        if len(g) < 7 or (date - g["date"].iloc[-1]).days != 1:
            sys.exit("error: need 7 consecutive complete days before --date")
        location = args.location
    else:
        try:
            p = json.loads(args.input)
            location, date = p["location"], pd.Timestamp(p["date"])
            g = pd.DataFrame(p["days"])[DAILY_COLS]
        except Exception as e:
            sys.exit(f"error: invalid input ({e}). Need location, date, and days=[>=7 daily dicts with {DAILY_COLS}]")
        if len(g) < 7 or not np.isfinite(g.values.astype(float)).all():
            sys.exit("error: provide >=7 finite daily records (oldest first)")
        g = g.astype(float)
    f = pd.DataFrame([feature_row(g, date, location, art["thresholds"])])[art["features"]]
    mm = float(max(0.0, art["model"].predict(f)[0]))
    print(json.dumps({"location": location, "date": str(date.date()),
                      "predicted_irrigation_requirement_mm": round(mm, 2),
                      "approx_liters_per_hectare": round(mm * 10000, 0),
                      "needs_irrigation": mm >= 1.0,
                      "assumptions": f"KC={art['kc']}, root zone {art['root_zone_mm']} mm; derived target, see README",
                      "model": art["model_name"]}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("train")
    pp = sp.add_parser("predict")
    pp.add_argument("--input"); pp.add_argument("--from-dataset", action="store_true")
    pp.add_argument("--location"); pp.add_argument("--date")
    a = ap.parse_args()
    train() if a.cmd == "train" else predict(a)
