import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from plotly.subplots import make_subplots
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from ml.dashboard_data import load_local_dashboard_data

# =====================================================================
# CONFIGURATION
# =====================================================================

load_dotenv()
PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="AgroFlow | Smart Agriculture",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Design tokens (one place to change the whole look)
COLORS = {
    "bg": "#0E1613",
    "surface": "#15211C",
    "surface_2": "#1B2B24",
    "border": "#27392F",
    "text": "#E8EFEA",
    "muted": "#8FA398",
    "leaf": "#6FCF97",
    "water": "#5AB8E6",
    "sun": "#F2B94B",
    "soil": "#C98B5E",
}
SERIES_COLORS = [COLORS["leaf"], COLORS["water"], COLORS["sun"], COLORS["soil"],
                 "#B79CED", "#F28B82"]

IRRIGATION_QUERY = "SELECT * FROM daily_irrigation_summary ORDER BY reading_date"
WEATHER_QUERY = "SELECT * FROM daily_weather_summary ORDER BY reading_date"

# =====================================================================
# STYLING
# =====================================================================

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background-color: {COLORS["bg"]};
    color: {COLORS["text"]};
}}

header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}

.block-container {{
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}}

section[data-testid="stSidebar"] {{
    background-color: {COLORS["surface"]};
    border-right: 1px solid {COLORS["border"]};
}}

h1, h2, h3, h4, p, label, span {{ color: {COLORS["text"]}; }}
h1 {{ font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0; }}
h2, h3 {{ font-weight: 600; letter-spacing: -0.01em; }}

/* KPI cards */
[data-testid="stMetric"] {{
    background-color: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 12px;
    padding: 18px 20px;
}}
[data-testid="stMetricLabel"] p {{
    color: {COLORS["muted"]} !important;
    font-size: 0.85rem;
    font-weight: 500;
}}
[data-testid="stMetricValue"] {{
    color: {COLORS["text"]} !important;
    font-weight: 700;
}}

/* Tabs */
button[data-baseweb="tab"] {{
    font-weight: 500;
    color: {COLORS["muted"]};
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: {COLORS["leaf"]};
}}
div[data-baseweb="tab-highlight"] {{ background-color: {COLORS["leaf"]}; }}
div[data-baseweb="tab-border"] {{ background-color: {COLORS["border"]}; }}

/* Chart containers */
[data-testid="stPlotlyChart"] {{
    background-color: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 12px;
    padding: 8px;
}}

/* Dataframes */
[data-testid="stDataFrame"] {{
    border: 1px solid {COLORS["border"]};
    border-radius: 12px;
    overflow: hidden;
}}

/* Buttons */
.stButton > button, .stDownloadButton > button {{
    background-color: {COLORS["surface_2"]};
    color: {COLORS["text"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 8px;
    font-weight: 500;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    border-color: {COLORS["leaf"]};
    color: {COLORS["leaf"]};
}}

hr {{ border-color: {COLORS["border"]}; }}

.subtitle {{
    color: {COLORS["muted"]};
    font-size: 1rem;
    margin-top: 0.25rem;
}}
</style>
""",
    unsafe_allow_html=True,
)

# =====================================================================
# DATABASE
# =====================================================================


@st.cache_resource
def get_engine():
    required = ["DB_USER", "DB_PASSWORD", "DB_HOST", "DB_NAME"]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(
            "Missing database settings: " + ", ".join(missing)
            + ". Add them to your .env file."
        )

    url = URL.create(
        drivername="mysql+pymysql",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", "3306")),
        database=os.getenv("DB_NAME"),
    )
    return create_engine(url, pool_pre_ping=True)


@st.cache_data(ttl=300, show_spinner=False)
def load_data(query: str) -> pd.DataFrame:
    with get_engine().connect() as connection:
        df = pd.read_sql(text(query), connection)
    df["reading_date"] = pd.to_datetime(df["reading_date"])
    return df


@st.cache_resource(show_spinner="Loading weather forecast model...")
def load_weather_bundle(model_path: str):
    import joblib
    return joblib.load(model_path)


# =====================================================================
# HELPERS
# =====================================================================


def style_figure(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    """Apply one consistent look to every chart."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=COLORS["text"]), x=0.01),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=COLORS["muted"]),
        height=height,
        margin=dict(l=16, r=16, t=56, b=16),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, title=None),
        colorway=SERIES_COLORS,
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["border"], title=None)
    fig.update_yaxes(gridcolor=COLORS["border"], zeroline=False, title=None)
    return fig


def smooth(df: pd.DataFrame, column: str, window: int, by: str | None = None) -> pd.Series:
    """Rolling mean; window=1 returns the raw values."""
    if window <= 1:
        return df[column]
    if by:
        return df.groupby(by)[column].transform(
            lambda s: s.rolling(window, min_periods=1).mean()
        )
    return df[column].rolling(window, min_periods=1).mean()


def week_over_week(df: pd.DataFrame, column: str, how: str = "sum"):
    """Compare the latest 7 days with the 7 days before. Returns % change or None."""
    if df.empty:
        return None
    end = df["reading_date"].max()
    recent = df[df["reading_date"] > end - pd.Timedelta(days=7)][column]
    previous = df[
        (df["reading_date"] <= end - pd.Timedelta(days=7))
        & (df["reading_date"] > end - pd.Timedelta(days=14))
    ][column]
    if recent.empty or previous.empty:
        return None
    a, b = getattr(recent, how)(), getattr(previous, how)()
    return None if b == 0 else (a - b) / b * 100


def fmt_delta(value):
    return None if value is None else f"{value:+.1f}% vs previous 7 days"


def line_chart(df, x, y, title, color=None, window=1, y_title=None, height=360):
    data = df.copy()
    data[y] = smooth(data, y, window, by=color)
    fig = px.line(data, x=x, y=y, color=color)
    if color is None:
        fig.update_traces(line=dict(color=COLORS["leaf"], width=2.5))
    else:
        fig.update_traces(line=dict(width=2.5))
    fig = style_figure(fig, title, height)
    if y_title:
        fig.update_yaxes(title=y_title)
    return fig


def bar_chart(df, x, y, title, color=None, bar_color=None, y_title=None, height=360):
    fig = px.bar(df, x=x, y=y, color=color, barmode="group")
    if color is None:
        fig.update_traces(marker_color=bar_color or COLORS["water"])
    fig = style_figure(fig, title, height)
    if y_title:
        fig.update_yaxes(title=y_title)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


# =====================================================================
# LOAD DATA
# =====================================================================

database_ready = all(os.getenv(key) for key in ["DB_USER", "DB_PASSWORD", "DB_HOST", "DB_NAME"])
data_source_label = "Bundled historical CSVs"
if database_ready:
    try:
        irrigation_all = load_data(IRRIGATION_QUERY)
        weather_all = load_data(WEATHER_QUERY)
        data_source_label = "MySQL analytics views"
    except Exception as error:
        st.warning("Database unavailable; showing bundled historical CSVs instead.")
        with st.expander("Database technical details"):
            st.exception(error)
        irrigation_all, weather_all = load_local_dashboard_data(PROJECT_ROOT)
else:
    irrigation_all, weather_all = load_local_dashboard_data(PROJECT_ROOT)

if (irrigation_all.empty or weather_all.empty) and data_source_label == "MySQL analytics views":
    st.warning("The database analytics views are empty; showing the bundled historical CSV demo instead.")
    irrigation_all, weather_all = load_local_dashboard_data(PROJECT_ROOT)
    data_source_label = "Bundled historical CSVs"
if irrigation_all.empty or weather_all.empty:
    st.error("No dashboard data is available in either the database views or bundled CSV files.")
    st.stop()

# =====================================================================
# SIDEBAR FILTERS
# =====================================================================

with st.sidebar:
    st.markdown("## 🌱 AgroFlow")
    st.caption("Smart agriculture analytics")
    st.caption(f"Data source: {data_source_label}")
    st.divider()

    min_date = min(irrigation_all["reading_date"].min(), weather_all["reading_date"].min()).date()
    max_date = max(irrigation_all["reading_date"].max(), weather_all["reading_date"].max()).date()

    date_range = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    all_locations = sorted(weather_all["location_name"].dropna().unique())
    selected_locations = st.multiselect(
        "Monitoring locations",
        options=all_locations,
        default=all_locations,
    )

    smoothing = st.select_slider(
        "Smoothing (rolling average)",
        options=[1, 3, 7, 14],
        value=1,
        format_func=lambda d: "Off" if d == 1 else f"{d} days",
    )

    st.divider()
    if st.button("Refresh data", width="stretch"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    st.caption(f"Data available: {min_date:%b %d, %Y} – {max_date:%b %d, %Y}")
    st.caption("Cached for 5 minutes.")

# date_input returns one date while the user is still picking the second
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start, end = date_range
else:
    start, end = min_date, max_date

in_range = lambda df: df[(df["reading_date"].dt.date >= start) & (df["reading_date"].dt.date <= end)]

irrigation = in_range(irrigation_all)
weather = in_range(weather_all)
weather = weather[weather["location_name"].isin(selected_locations)]

if irrigation.empty and weather.empty:
    st.info("No data matches these filters. Widen the date range or select a location.")
    st.stop()

# =====================================================================
# HEADER
# =====================================================================

st.title("AgroFlow")
st.markdown(
    '<p class="subtitle">Irrigation, soil and weather monitoring across your fields.</p>',
    unsafe_allow_html=True,
)

# =====================================================================
# KPI CARDS
# =====================================================================

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric(
    "Irrigation readings",
    f"{int(irrigation['total_readings'].sum()):,}",
    fmt_delta(week_over_week(irrigation, "total_readings", "sum")),
)
k2.metric(
    "Weather readings",
    f"{int(weather['total_readings'].sum()):,}",
    fmt_delta(week_over_week(weather, "total_readings", "sum")),
)
k3.metric(
    "Pump activations",
    f"{int(irrigation['pump_on_count'].sum()):,}",
    fmt_delta(week_over_week(irrigation, "pump_on_count", "sum")),
    delta_color="off",
)
k4.metric(
    "Avg temperature",
    f"{weather['avg_temperature'].mean():.1f} °C" if not weather.empty else "–",
    fmt_delta(week_over_week(weather, "avg_temperature", "mean")),
    delta_color="off",
)
k5.metric(
    "Locations monitored",
    f"{weather['location_name'].nunique()}",
)

st.write("")

# =====================================================================
# TABS
# =====================================================================

tab_overview, tab_irrigation, tab_weather, tab_ml, tab_data = st.tabs(
    ["Overview", "Irrigation", "Weather", "ML Intelligence", "Data"]
)

# ---------------- OVERVIEW ----------------
with tab_overview:
    left, right = st.columns(2)

    with left:
        # Soil resistance (line) vs pump activations (bars) on one chart
        combo = make_subplots(specs=[[{"secondary_y": True}]])
        combo.add_trace(
            go.Bar(x=irrigation["reading_date"], y=irrigation["pump_on_count"],
                   name="Pump activations", marker_color=COLORS["water"], opacity=0.55),
            secondary_y=False,
        )
        combo.add_trace(
            go.Scatter(x=irrigation["reading_date"],
                       y=smooth(irrigation, "avg_soil_resistance", smoothing),
                       name="Soil resistance", mode="lines",
                       line=dict(color=COLORS["soil"], width=2.5)),
            secondary_y=True,
        )
        combo = style_figure(combo, "Soil resistance and pump activity")
        combo.update_yaxes(title_text="Activations", secondary_y=False)
        combo.update_yaxes(title_text="Resistance", showgrid=False, secondary_y=True)
        show(combo)

    with right:
        if weather.empty:
            st.info("Select at least one location to see weather charts.")
        else:
            show(line_chart(weather, "reading_date", "avg_temperature",
                            "Temperature by location", color="location_name",
                            window=smoothing, y_title="°C"))

    if not weather.empty:
        daily_rain = weather.groupby("reading_date", as_index=False)["total_precipitation"].sum()
        show(bar_chart(daily_rain, "reading_date", "total_precipitation",
                       "Total precipitation (selected locations)",
                       bar_color=COLORS["water"], y_title="mm", height=300))

# ---------------- IRRIGATION ----------------
with tab_irrigation:
    c1, c2 = st.columns(2)
    with c1:
        show(line_chart(irrigation, "reading_date", "avg_soil_resistance",
                        "Daily average soil resistance", window=smoothing))
    with c2:
        show(line_chart(irrigation, "reading_date", "avg_temperature",
                        "Daily average temperature", window=smoothing, y_title="°C"))

    show(bar_chart(irrigation, "reading_date", "pump_on_count",
                   "Daily pump activation count", bar_color=COLORS["water"], height=320))

# ---------------- WEATHER ----------------
with tab_weather:
    if weather.empty:
        st.info("Select at least one location in the sidebar.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            show(line_chart(weather, "reading_date", "avg_temperature",
                            "Temperature trends", color="location_name",
                            window=smoothing, y_title="°C"))
        with c2:
            show(line_chart(weather, "reading_date", "avg_humidity",
                            "Humidity trends", color="location_name",
                            window=smoothing, y_title="%"))

        show(bar_chart(weather, "reading_date", "total_precipitation",
                       "Daily precipitation", color="location_name",
                       y_title="mm", height=340))
        if "avg_soil_moisture" in weather.columns:
            show(line_chart(weather, "reading_date", "avg_soil_moisture",
                            "Topsoil moisture by location", color="location_name",
                            window=smoothing, y_title="m³/m³", height=320))
        if "total_et0_mm" in weather.columns:
            show(line_chart(weather, "reading_date", "total_et0_mm",
                            "Daily reference evapotranspiration (ET₀)", color="location_name",
                            window=smoothing, y_title="mm/day", height=320))

        # Per-location summary table
        summary = (
            weather.groupby("location_name")
            .agg(
                avg_temperature=("avg_temperature", "mean"),
                avg_humidity=("avg_humidity", "mean"),
                total_precipitation=("total_precipitation", "sum"),
                readings=("total_readings", "sum"),
            )
            .round(1)
            .reset_index()
            .rename(columns={
                "location_name": "Location",
                "avg_temperature": "Avg temp (°C)",
                "avg_humidity": "Avg humidity (%)",
                "total_precipitation": "Rainfall (mm)",
                "readings": "Readings",
            })
        )
        st.subheader("Location summary")
        st.dataframe(summary, width="stretch", hide_index=True)

# ---------------- ML INTELLIGENCE ----------------
with tab_ml:
    st.subheader("Irrigation pump-state model")
    st.caption("This classifier estimates historical pump ON/OFF labels; it does not calculate a water volume or crop water requirement.")
    ml_dir = PROJECT_ROOT / "ml" / "artifacts"
    pump_report_path = ml_dir / "evaluation_report.json"
    if not pump_report_path.exists():
        st.warning("Pump model evaluation report is not present. Run `python ml/train_irrigation_model.py`.")
    else:
        pump_report = json.loads(pump_report_path.read_text())
        pump_name = pump_report.get("selected_model_by_validation_f1_then_balanced_accuracy", "random_forest")
        pump_scores = pump_report.get("held_out_test_metrics", {}).get(pump_name, {})
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Held-out accuracy", f"{pump_scores.get('accuracy', 0):.1%}")
        p2.metric("Balanced accuracy", f"{pump_scores.get('balanced_accuracy', 0):.1%}")
        p3.metric("ROC AUC", f"{pump_scores.get('roc_auc', 0):.3f}")
        p4.metric("Pump ON F1", f"{pump_scores.get('f1_on', 0):.3f}")
        st.caption(f"Validation-selected pump model: {pump_name.replace('_', ' ').title()}. Metrics above are from the later chronological test set.")
        st.warning("The current pump classifier is near chance. Do not use it for field actuation or as a reliable irrigation recommendation.")
        cm_col, report_col = st.columns([1, 1])
        with cm_col:
            cm_path = ml_dir / "confusion_matrix.png"
            if cm_path.exists():
                st.image(str(cm_path), caption="Confusion matrix on the later chronological test period", width="stretch")
            else:
                st.info("Confusion matrix will appear after retraining the pump model.")
        with report_col:
            class_report_path = ml_dir / "classification_report.json"
            if class_report_path.exists():
                class_report = json.loads(class_report_path.read_text())
                class_table = pd.DataFrame(class_report).T
                st.markdown("**Per-class held-out classification report**")
                st.dataframe(class_table.round(3), width="stretch")
            st.caption(f"Test interval: {pump_report['dataset_audit']['split']['test']['start']} to {pump_report['dataset_audit']['split']['test']['end']}")

    st.divider()
    st.subheader("Archived weather and soil — next-hour model")
    st.caption("The separate 3-location hourly Open-Meteo archive supports an experimental next-hour forecast. It is not live sensor data or a current weather forecast, and it is not joined to the pump labels.")
    weather_model_dir = ml_dir / "weather_forecast"
    weather_metrics_path = weather_model_dir / "model_comparison.csv"
    weather_raw_path = PROJECT_ROOT / "data_ingestion/data/raw/weather_soil_delta_multi.csv"
    weather_model_path = weather_model_dir / "weather_forecast_model.joblib"
    if not weather_model_path.exists() or not weather_metrics_path.exists():
        st.info("Train the separate weather model with `python ml/weather_forecast.py` to populate this section.")
    else:
        wm = pd.read_csv(weather_metrics_path)
        weather_report_path = weather_model_dir / "evaluation_report.json"
        weather_report = json.loads(weather_report_path.read_text()) if weather_report_path.exists() else {}
        selected_weather_model = weather_report.get("selected_deployment_model")
        if selected_weather_model:
            target_selection = weather_report.get("selected_model_by_target", {})
            selected_detail = ", ".join(f"{target}: {name}" for target, name in target_selection.items())
            detail_text = f" Target-wise choices: {selected_detail}." if selected_detail else ""
            st.caption(f"Deployment candidate selected on a chronological validation subset: {selected_weather_model}.{detail_text} Final-period metrics below are held out and were not used for model selection.")
        st.markdown("**Chronological holdout metrics (forecast next hour)**")
        st.dataframe(wm.round(4), width="stretch", hide_index=True)
        weaker_targets = []
        if selected_weather_model and "persistence" in weather_report.get("test_metrics", {}):
            selected_metrics = weather_report["test_metrics"][selected_weather_model]
            persistence_metrics = weather_report["test_metrics"]["persistence"]
            weaker_targets = [
                f"{target} (MAE {selected_metrics[target]['mae']:.4g} vs persistence {persistence_metrics[target]['mae']:.4g})"
                for target in selected_metrics
                if selected_metrics[target]["mae"] > persistence_metrics[target]["mae"]
            ]
        if weaker_targets:
            st.warning("On the held-out period, the deployment candidate has higher MAE than the simple persistence baseline for: " + "; ".join(weaker_targets) + ". Interpret those forecasts cautiously.")
        importance_chart = weather_model_dir / "weather_permutation_importance.png"
        if importance_chart.exists():
            st.image(str(importance_chart), caption="Permutation sensitivity on a sample of the chronological test period (positive means higher MAE after shuffling). Correlated variables can share importance; this is not causal attribution.", width="stretch")
        if weather_raw_path.exists():
            try:
                from ml.weather_forecast import predict_next_hour
                weather_raw = pd.read_csv(weather_raw_path, parse_dates=["time"])
                locations_for_model = sorted(weather_raw["location"].dropna().unique())
                chosen_location = st.selectbox("Weather replay location", locations_for_model)
                loc_data = weather_raw[weather_raw["location"] == chosen_location].sort_values("time")
                replay_days = sorted(loc_data["time"].dt.date.unique())
                replay_day = st.selectbox("Historical replay date", replay_days, index=len(replay_days) - 1, format_func=lambda x: x.strftime("%Y-%m-%d"))
                day_rows = loc_data[loc_data["time"].dt.date == replay_day]
                replay_time = st.selectbox("Forecast from hour", day_rows["time"].tolist(), index=len(day_rows) - 1, format_func=lambda x: x.strftime("%Y-%m-%d %H:%M"))
                history = loc_data[loc_data["time"] <= replay_time]
                weather_bundle = load_weather_bundle(str(weather_model_path))
                forecast = predict_next_hour(history, bundle=weather_bundle, location=chosen_location)
                st.caption(f"Historical replay at {chosen_location}, using observations through {replay_time:%Y-%m-%d %H:%M}. Forecast horizon: one hour. This is an archive demonstration, not a forecast for today.")
                f1, f2, f3, f4 = st.columns(4)
                f1.metric("Soil moisture 0–7 cm", f"{forecast['soil_moisture_0_to_7cm']:.3f} m³/m³")
                f2.metric("Precipitation", f"{forecast['precipitation']:.3f} mm")
                f3.metric("ET₀", f"{forecast['et0_fao_evapotranspiration']:.3f} mm")
                f4.metric("Air temperature", f"{forecast['temperature_2m']:.1f} °C")
                st.caption("Forecasts are one-hour-ahead experimental predictions from archived model-derived data; do not use them alone to schedule irrigation.")
            except Exception as error:
                st.error("Weather forecast could not be loaded. Retrain the weather model and verify its artifact version.")
                with st.expander("Technical details"):
                    st.exception(error)

# ---------------- DATA ----------------
with tab_data:
    st.subheader("Irrigation data")
    st.dataframe(irrigation, width="stretch", hide_index=True)
    st.download_button(
        "Download irrigation CSV",
        irrigation.to_csv(index=False).encode("utf-8"),
        file_name="agroflow_irrigation.csv",
        mime="text/csv",
    )

    st.write("")
    st.subheader("Weather data")
    st.dataframe(weather, width="stretch", hide_index=True)
    st.download_button(
        "Download weather CSV",
        weather.to_csv(index=False).encode("utf-8"),
        file_name="agroflow_weather.csv",
        mime="text/csv",
    )
