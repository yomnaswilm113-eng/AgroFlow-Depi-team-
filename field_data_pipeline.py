"""
AGRINOVA – Irrigation & Weather analytics pipeline (for REAL field data)
=======================================================================
Covers: descriptive statistics, outliers, trends/seasonality, governorate
comparison (Dakahlia / Gharbia / Kafr El Sheikh), KPIs, charts, summary JSON.

Usage
-----
  python field_data_pipeline.py --irrigation irrigation.csv --weather weather.csv
  python field_data_pipeline.py --irrigation irrigation.csv           # weather optional
  python field_data_pipeline.py --irrigation i.csv --weather w.csv --out results_real

Expected columns (names are case-insensitive; extra columns are kept)
---------------------------------------------------------------------
irrigation.csv : date, governorate, [field_id], water_m3, [area_feddan | area_ha],
                 [soil_moisture_pct], [yield_ton_ha], [crop]
weather.csv    : date, governorate, temp_c [or tmean/tmax/tmin], rainfall_mm,
                 [humidity_pct], [wind_ms], [solar_mj_m2], [eto_mm]
One row per field/day (irrigation) and per governorate/day (weather).
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GOVS = {"dakahlia": "Dakahlia", "gharbia": "Gharbia", "kafr el sheikh": "Kafr El Sheikh",
        "kafr elsheikh": "Kafr El Sheikh", "kafr el-sheikh": "Kafr El Sheikh",
        "kafrelsheikh": "Kafr El Sheikh", "kafr alsheikh": "Kafr El Sheikh"}
FEDDAN_HA = 0.42  # 1 feddan ≈ 0.42 ha


# ------------------------------------------------------------------ loading
def _norm_cols(df):
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df

def _norm_gov(s):
    return s.astype(str).str.strip().str.lower().map(lambda x: GOVS.get(x, x.title()))

def load(path, kind):
    df = _norm_cols(pd.read_csv(path) if str(path).endswith(".csv") else pd.read_excel(path))
    for must in ("date", "governorate"):
        if must not in df:
            raise ValueError(f"{kind}: missing required column '{must}'")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["governorate"] = _norm_gov(df["governorate"])
    n0 = len(df)
    df = df.dropna(subset=["date"]).drop_duplicates()
    print(f"[{kind}] {len(df)} rows ({n0-len(df)} dropped: bad date/duplicates); "
          f"governorates: {sorted(df.governorate.unique())}")
    return df

def add_area_ha(df):
    if "area_ha" in df: return df
    if "area_feddan" in df: df["area_ha"] = df["area_feddan"] * FEDDAN_HA
    return df


# ------------------------------------------------------------------ stats helpers
def quality_report(df, name):
    rep = pd.DataFrame({"missing_%": df.isna().mean() * 100, "dtype": df.dtypes.astype(str)})
    rep.round(2).to_csv(OUT / f"quality_{name}.csv")
    return rep

def describe(df, cols, by="governorate"):
    cols = [c for c in cols if c in df]
    d = df.groupby(by)[cols].agg(["count", "mean", "median", "std", "min", "max",
                                  lambda s: s.quantile(.25), lambda s: s.quantile(.75),
                                  "skew"])
    d.columns = ["_".join(map(lambda x: getattr(x, "__name__", str(x)), c)).replace("<lambda_0>", "q25")
                 .replace("<lambda_1>", "q75") for c in d.columns]
    return d

def outliers(df, col, by="governorate", k=1.5):
    """IQR fence (per governorate) + robust z (MAD). Returns flagged rows."""
    out = []
    for g, d in df.groupby(by):
        s = d[col].dropna()
        if len(s) < 8: continue
        q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        mad = np.median(np.abs(s - s.median()))
        # MAD can be zero for constant / heavily repeated measurements.
        rz = (0.6745 * (d[col] - s.median()) / mad) if mad > 0 else pd.Series(np.nan, index=d.index)
        f = d[(d[col] < lo) | (d[col] > hi)].copy()
        f["robust_z"] = rz.loc[f.index]; f["fence_lo"] = lo; f["fence_hi"] = hi; f["variable"] = col
        out.append(f)
    return pd.concat(out) if out else pd.DataFrame()

def mann_kendall(y):
    """Mann–Kendall trend test (no tie correction needed for continuous data) + Theil-Sen slope."""
    y = np.asarray(y, float); y = y[~np.isnan(y)]; n = len(y)
    if n < 8: return dict(n=n, tau=np.nan, p=np.nan, sen_slope=np.nan)
    tau, p = stats.kendalltau(np.arange(n), y)
    slope = stats.theilslopes(y, np.arange(n))[0]
    return dict(n=n, tau=tau, p=p, sen_slope=slope)

def compare_groups(df, col, by="governorate"):
    groups = [g[col].dropna().values for _, g in df.groupby(by) if g[col].notna().sum() >= 3]
    if len(groups) < 2: return None
    H, p_kw = stats.kruskal(*groups)
    F, p_an = stats.f_oneway(*groups)
    n = sum(map(len, groups)); eps2 = (H - len(groups) + 1) / (n - len(groups))  # epsilon² effect size
    res = dict(variable=col, kruskal_H=H, kruskal_p=p_kw, anova_F=F, anova_p=p_an, epsilon_sq=eps2)
    # pairwise Mann-Whitney with Holm correction
    names = [g for g, d in df.groupby(by) if d[col].notna().sum() >= 3]
    pw = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = df.loc[df[by] == names[i], col].dropna(); b = df.loc[df[by] == names[j], col].dropna()
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            cliff = 2 * u / (len(a) * len(b)) - 1
            pw.append(dict(variable=col, a=names[i], b=names[j], p_raw=p, cliffs_delta=cliff,
                           median_a=a.median(), median_b=b.median()))
    pw = pd.DataFrame(pw).sort_values("p_raw")
    m = len(pw)
    pw["p_holm"] = np.minimum(1, (pw["p_raw"] * (m - np.arange(m))).cummax())
    return res, pw


# ------------------------------------------------------------------ main analysis
def run(irr_path, wx_path, out):
    global OUT
    OUT = Path(out); (OUT / "charts").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    summary = {}

    irr = add_area_ha(load(irr_path, "irrigation"))
    wx = load(wx_path, "weather") if wx_path else None
    quality_report(irr, "irrigation")
    if wx is not None: quality_report(wx, "weather")

    # ---- derived irrigation metrics
    if {"water_m3", "area_ha"} <= set(irr.columns):
        irr["water_mm"] = irr["water_m3"] / (irr["area_ha"] * 10)  # 1 mm over 1 ha = 10 m3
    irr["month"] = irr["date"].dt.to_period("M").dt.to_timestamp()
    if "yield_ton_ha" in irr and "water_m3" in irr and "area_ha" in irr:
        irr["wue_kg_m3"] = irr["yield_ton_ha"] * irr["area_ha"] * 1000 / irr["water_m3"]

    # ---- 1. descriptive stats
    icols = [c for c in ["water_m3", "water_mm", "soil_moisture_pct", "yield_ton_ha", "wue_kg_m3"] if c in irr]
    describe(irr, icols).round(3).to_csv(OUT / "descriptive_irrigation.csv")
    if wx is not None:
        wcols = [c for c in ["temp_c", "tmean", "tmax", "tmin", "rainfall_mm", "humidity_pct",
                             "wind_ms", "solar_mj_m2", "eto_mm"] if c in wx]
        describe(wx, wcols).round(3).to_csv(OUT / "descriptive_weather.csv")
    else: wcols = []

    # ---- 2. outliers
    flagged = pd.concat([outliers(irr, c) for c in icols[:3]] +
                        ([outliers(wx, c) for c in wcols] if wx is not None else []),
                        ignore_index=True)
    flagged.to_csv(OUT / "outliers_flagged.csv", index=False)
    summary["outliers_by_variable"] = flagged["variable"].value_counts().to_dict() if len(flagged) else {}

    # ---- 3. trends & seasonality
    trend_rows = []
    series = [("irrigation", irr, c) for c in icols[:2]] + [("weather", wx, c) for c in wcols] if wx is not None \
        else [("irrigation", irr, c) for c in icols[:2]]
    for src, d, c in series:
        for g, dd in d.groupby("governorate"):
            m = dd.set_index("date")[c].resample("MS").mean()
            r = mann_kendall(m.values); r.update(source=src, governorate=g, variable=c)
            trend_rows.append(r)
    pd.DataFrame(trend_rows).to_csv(OUT / "trends_mann_kendall.csv", index=False)

    # ---- 4. governorate comparison
    comp, pws = [], []
    for c in icols:
        r = compare_groups(irr, c)
        if r: comp.append(r[0]); pws.append(r[1])
    if wx is not None:
        for c in wcols:
            r = compare_groups(wx, c)
            if r: comp.append(r[0]); pws.append(r[1])
    pd.DataFrame(comp).to_csv(OUT / "governorate_tests.csv", index=False)
    if pws: pd.concat(pws).to_csv(OUT / "governorate_pairwise.csv", index=False)

    # ---- 5. weather ↔ irrigation relation
    if wx is not None:
        # Aggregate to a common governorate-day grain before joining. Do not
        # merge field-level rows with governorate-level weather (many-to-one bias).
        wx_daily = wx.copy()
        wx_daily["date"] = wx_daily["date"].dt.normalize()
        wd = wx_daily.groupby(["governorate", "date"]).mean(numeric_only=True).reset_index()
        irr_daily = irr.copy()
        irr_daily["date"] = irr_daily["date"].dt.normalize()
        idd = irr_daily.groupby(["governorate", "date"]).agg(
            **{c: (c, "mean") for c in icols if c in irr_daily}).reset_index()
        j = idd.merge(wd, on=["governorate", "date"], how="inner", validate="one_to_one")
        summary["joined_rows"] = len(j)
        if len(j) > 20 and "water_mm" in j:
            cor = j[[c for c in ["water_mm"] + wcols if c in j]].corr(method="spearman")["water_mm"].drop("water_mm")
            cor.to_csv(OUT / "irrigation_vs_weather_spearman.csv")
            # lagged rainfall effect (0–3 day lag) per governorate
            lag_rows = []
            if "rainfall_mm" in j:
                for g, dd in j.sort_values("date").groupby("governorate"):
                    # Reindex to calendar days so a missing date is not treated as
                    # a one-day lag. Missing observations remain NaN.
                    dd = dd.set_index("date").sort_index()
                    calendar = pd.date_range(dd.index.min(), dd.index.max(), freq="D")
                    dd = dd.reindex(calendar)
                    for L in range(0, 4):
                        x = dd["rainfall_mm"].shift(L); y = dd["water_mm"]
                        ok = x.notna() & y.notna()
                        if ok.sum() > 10:
                            rho, p = stats.spearmanr(x[ok], y[ok])
                            lag_rows.append(dict(governorate=g, lag_days=L, n=int(ok.sum()), spearman=rho, p=p))
                pd.DataFrame(lag_rows).to_csv(OUT / "rain_lag_effect.csv", index=False)
            j.to_csv(OUT / "joined_irrigation_weather.csv", index=False)

    # ---- 6. KPIs
    kp = irr.groupby("governorate").agg(
        records=("date", "count"),
        total_water_m3=("water_m3", "sum") if "water_m3" in irr else ("date", "count"),
        mean_water_mm=("water_mm", "mean") if "water_mm" in irr else ("date", "count"),
    )
    if "wue_kg_m3" in irr: kp["median_WUE_kg_per_m3"] = irr.groupby("governorate")["wue_kg_m3"].median()
    if "yield_ton_ha" in irr: kp["mean_yield_t_ha"] = irr.groupby("governorate")["yield_ton_ha"].mean()
    if "soil_moisture_pct" in irr:
        kp["pct_days_soil_moisture_below_30"] = irr.groupby("governorate")["soil_moisture_pct"].apply(
            lambda s: (s < 30).mean() * 100)   # threshold = EDIT to your crop/soil
    if "water_mm" in irr:
        cv = irr.groupby("governorate")["water_mm"].agg(lambda s: s.std() / s.mean() * 100)
        kp["irrigation_CV_%"] = cv     # uniformity: lower = more consistent scheduling
    if wx is not None and "rainfall_mm" in wx:
        kp["rain_days_pct"] = wx.groupby("governorate")["rainfall_mm"].apply(lambda s: (s > 1).mean() * 100)
        kp["total_rain_mm"] = wx.groupby("governorate")["rainfall_mm"].sum()
    if wx is not None and "eto_mm" in wx and "water_mm" in irr:
        # Match dates and aggregate irrigation depth to governorate-day first.
        # Sum daily mean field depth / summed daily ETo; avoid comparing a
        # field-row sum to a single weather series (inflates ratio with field count).
        irr_d = irr.copy(); irr_d["date"] = irr_d["date"].dt.normalize()
        wx_d = wx.copy(); wx_d["date"] = wx_d["date"].dt.normalize()
        w_daily = irr_d.groupby(["governorate", "date"])["water_mm"].mean().reset_index(name="mean_water_mm")
        e_daily = wx_d.groupby(["governorate", "date"])["eto_mm"].mean().reset_index(name="eto_mm")
        matched = w_daily.merge(e_daily, on=["governorate", "date"], how="inner", validate="one_to_one")
        ratio = matched.groupby("governorate").agg(water_sum=("mean_water_mm", "sum"), eto_sum=("eto_mm", "sum"))
        kp["irrigation_to_ETo_ratio"] = ratio["water_sum"] / ratio["eto_sum"].replace(0, np.nan)
    kp.round(3).to_csv(OUT / "kpis_by_governorate.csv")
    summary["kpis"] = kp.round(3).to_dict(orient="index")

    # ---- 7. charts
    cmap = {"Dakahlia": "#1565c0", "Gharbia": "#2e7d32", "Kafr El Sheikh": "#ef6c00"}
    gl = sorted(irr.governorate.unique())
    col = lambda g: cmap.get(g, None)

    if "water_mm" in irr:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        data = [irr.loc[irr.governorate == g, "water_mm"].dropna() for g in gl]
        bp = ax.boxplot(data, labels=gl, showfliers=True, patch_artist=True)
        for patch, g in zip(bp["boxes"], gl):
            patch.set_facecolor(col(g) or "#90a4ae"); patch.set_alpha(.6)
        ax.set_ylabel("Irrigation depth (mm)"); ax.set_title("Irrigation depth by governorate")
        fig.tight_layout(); fig.savefig(OUT / "charts/01_irrigation_box.png", dpi=160); plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        for g in gl:
            m = irr[irr.governorate == g].groupby("month")["water_mm"].mean()
            ax.plot(m.index, m.values, marker="o", ms=3, label=g, color=col(g))
        ax.set_ylabel("Mean irrigation depth (mm)"); ax.legend(); ax.set_title("Monthly irrigation trend")
        fig.tight_layout(); fig.savefig(OUT / "charts/02_irrigation_monthly.png", dpi=160); plt.close(fig)

    if wx is not None:
        wvars = [c for c in ["temp_c", "tmean", "rainfall_mm", "humidity_pct"] if c in wx][:4]
        if wvars:
            fig, axs = plt.subplots(2, 2, figsize=(11, 7)); axs = axs.ravel()
            for ax, c in zip(axs, wvars):
                for g in gl:
                    m = wx[wx.governorate == g].set_index("date")[c].resample("MS").mean()
                    ax.plot(m.index, m.values, label=g, color=col(g))
                ax.set_title(c); ax.legend(fontsize=7)
            fig.tight_layout(); fig.savefig(OUT / "charts/03_weather_monthly.png", dpi=160); plt.close(fig)

        if "joined_irrigation_weather.csv" in [p.name for p in OUT.iterdir()] and "water_mm" in j:
            keep = [c for c in ["water_mm"] + wcols if c in j]
            fig, ax = plt.subplots(figsize=(6.5, 5))
            cm = j[keep].corr(method="spearman")
            im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_xticks(range(len(keep))); ax.set_xticklabels(keep, rotation=45, ha="right")
            ax.set_yticks(range(len(keep))); ax.set_yticklabels(keep)
            for a in range(len(keep)):
                for b in range(len(keep)): ax.text(b, a, f"{cm.values[a,b]:.2f}", ha="center", va="center", fontsize=7)
            fig.colorbar(im, fraction=.046); ax.set_title("Irrigation vs weather (Spearman)")
            fig.tight_layout(); fig.savefig(OUT / "charts/04_irrigation_weather_corr.png", dpi=160); plt.close(fig)

    if "wue_kg_m3" in irr:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(kp.index, kp["median_WUE_kg_per_m3"], color=[col(g) or "#90a4ae" for g in kp.index])
        ax.set_ylabel("Median WUE (kg yield / m³ water)"); ax.set_title("Water-use efficiency")
        fig.tight_layout(); fig.savefig(OUT / "charts/05_wue.png", dpi=160); plt.close(fig)

    if len(flagged):
        fig, ax = plt.subplots(figsize=(8, 4))
        flagged.groupby(["variable", "governorate"]).size().unstack(fill_value=0).plot.bar(ax=ax, color=[col(g) for g in gl if g in flagged.governorate.unique()])
        ax.set_ylabel("# outliers (IQR rule)"); ax.set_title("Outliers per variable and governorate"); plt.xticks(rotation=30)
        fig.tight_layout(); fig.savefig(OUT / "charts/06_outliers.png", dpi=160); plt.close(fig)

    with open(OUT / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("Done ->", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--irrigation", required=True)
    ap.add_argument("--weather")
    ap.add_argument("--out", default="results_field_data")
    a = ap.parse_args()
    run(a.irrigation, a.weather, a.out)
