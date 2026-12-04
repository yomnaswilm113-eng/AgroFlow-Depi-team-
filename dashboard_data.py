"""Dashboard data adapters for AgroFlow's bundled historical CSVs.

These helpers produce the same daily column contract as analytics_views.sql,
allowing the existing dashboard to run without a live MySQL deployment.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_local_dashboard_data(project_root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(project_root)
    irrigation_path = root / "data_ingestion/data/raw/irrigation_labels.csv"
    weather_path = root / "data_ingestion/data/raw/weather_soil_delta_multi.csv"
    if not irrigation_path.exists() or not weather_path.exists():
        missing = [str(p) for p in (irrigation_path, weather_path) if not p.exists()]
        raise FileNotFoundError("Required local data file(s) missing: " + ", ".join(missing))

    irrigation = pd.read_csv(irrigation_path, parse_dates=["timestamp"])
    irrigation = irrigation.dropna(subset=["timestamp"])
    irrigation["reading_date"] = irrigation["timestamp"].dt.floor("D")
    for col in ["soil_resistance", "temperature_C", "humidity_pct", "pump_actual", "rain_flag"]:
        if col in irrigation:
            irrigation[col] = pd.to_numeric(irrigation[col], errors="coerce")
    irrigation_daily = (
        irrigation.groupby("reading_date", as_index=False)
        .agg(
            total_readings=("timestamp", "size"),
            avg_temperature=("temperature_C", "mean"),
            avg_humidity=("humidity_pct", "mean"),
            avg_soil_resistance=("soil_resistance", "mean"),
            pump_on_count=("pump_actual", "sum"),
            rainy_readings=("rain_flag", "sum"),
        )
        .sort_values("reading_date")
        .reset_index(drop=True)
    )

    weather = pd.read_csv(weather_path, parse_dates=["time"])
    weather = weather.dropna(subset=["time", "location"])
    weather["reading_date"] = weather["time"].dt.floor("D")
    weather_daily = (
        weather.groupby(["location", "reading_date"], as_index=False)
        .agg(
            total_readings=("time", "size"),
            avg_temperature=("temperature_2m", "mean"),
            avg_humidity=("relative_humidity_2m", "mean"),
            total_precipitation=("precipitation", "sum"),
            total_et0_mm=("et0_fao_evapotranspiration", "sum"),
            avg_wind_speed=("wind_speed_10m", "mean"),
            avg_soil_moisture=("soil_moisture_0_to_7cm", "mean"),
        )
        .rename(columns={"location": "location_name"})
        .sort_values(["reading_date", "location_name"])
        .reset_index(drop=True)
    )
    return irrigation_daily, weather_daily
