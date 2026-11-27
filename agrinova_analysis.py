"""
AGRINOVA – Analytics on the numbers that actually exist in the report PDF
=========================================================================
Source: AGRINOVA_FINAL_FINAL.pdf
  * Fig. 8  (p.38)  Correlation heatmap, 18 variables  -> transcribed below
  * Table 4 (p.69)  Yield-category classifiers accuracy
  * Table 5 (p.73)  Disease classifiers accuracy
  * Sec. 1.4 + Results (p.14, p.72)  success criteria & reported results

IMPORTANT: the PDF contains NO raw irrigation / weather time series and NO
governorate-level data (Dakahlia / Gharbia / Kafr El Sheikh). Everything here
is derived from the published correlation matrix and reported metrics only.
For raw data use field_data_pipeline.py.

Run:  python agrinova_analysis.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
CH = OUT / "charts"
CH.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# 1. Correlation matrix transcribed from Fig. 8 (rounded to 2 decimals)
# --------------------------------------------------------------------------
VARS = ["Fertility", "Photoperiod", "Temperature", "Rainfall", "pH", "Light_Hours",
        "Light_Intensity", "Rh", "Nitrogen", "Phosphorus", "Potassium", "Yield",
        "Category_pH", "Soil_Type", "Season", "N_Ratio", "P_Ratio", "K_Ratio"]
M = [
 [1.00,-0.13,-0.20, 0.13,-0.02, 0.18, 0.06, 0.23, 0.48, 0.02, 0.23,-0.35,-0.02,-0.42,-0.20,-0.17,-0.09, 0.11],
 [-0.13,1.00, 0.24,-0.03,-0.17,-0.59,-0.03, 0.12, 0.06,-0.13, 0.02, 0.23,-0.07, 0.16, 0.05, 0.10, 0.06,-0.10],
 [-0.20,0.24, 1.00,-0.17,-0.05,-0.25, 0.21, 0.18,-0.05,-0.01, 0.02, 0.46,-0.07, 0.39, 0.18,-0.04,-0.09,-0.16],
 [ 0.13,-0.03,-0.17,1.00, 0.19, 0.06,-0.18,-0.05,-0.19,-0.29,-0.21,-0.48, 0.08,-0.07,-0.14,-0.13,-0.04, 0.05],
 [-0.02,-0.17,-0.05,0.19, 1.00, 0.25,-0.09,-0.29,-0.39, 0.30,-0.23,-0.23, 0.37,-0.06,-0.06, 0.09, 0.05, 0.06],
 [ 0.18,-0.59,-0.25,0.06, 0.25, 1.00, 0.28,-0.23,-0.02, 0.21, 0.14,-0.34, 0.04,-0.14,-0.04,-0.22,-0.18, 0.07],
 [ 0.06,-0.03, 0.21,-0.18,-0.09,0.28, 1.00,-0.25, 0.22, 0.23, 0.58, 0.14,-0.09, 0.08, 0.10,-0.39,-0.33,-0.19],
 [ 0.23, 0.12, 0.18,-0.05,-0.29,-0.23,-0.25,1.00, 0.11,-0.47,-0.19, 0.22,-0.10,-0.06, 0.12, 0.38, 0.37, 0.25],
 [ 0.48, 0.06,-0.05,-0.19,-0.39,-0.02, 0.22, 0.11,1.00, 0.24, 0.75,-0.06,-0.28,-0.27,-0.04,-0.14,-0.12,-0.08],
 [ 0.02,-0.13,-0.01,-0.29, 0.30, 0.21, 0.23,-0.47, 0.24,1.00, 0.40, 0.10, 0.04,-0.06,-0.10, 0.13, 0.10,-0.03],
 [ 0.23, 0.02, 0.02,-0.21,-0.23, 0.14, 0.58,-0.19, 0.75, 0.40,1.00, 0.18,-0.26,-0.17, 0.02,-0.19,-0.17,-0.05],
 [-0.35, 0.23, 0.46,-0.48,-0.23,-0.34, 0.14, 0.22,-0.06, 0.10, 0.18,1.00,-0.12, 0.49, 0.11, 0.45, 0.42, 0.35],
 [-0.02,-0.07,-0.07, 0.08, 0.37, 0.04,-0.09,-0.10,-0.28, 0.04,-0.26,-0.12,1.00,-0.05,-0.06, 0.09, 0.11, 0.11],
 [-0.42, 0.16, 0.39,-0.07,-0.06,-0.14, 0.08,-0.06,-0.27,-0.06,-0.17, 0.49,-0.05,1.00, 0.03, 0.21, 0.26, 0.24],
 [-0.20, 0.05, 0.18,-0.14,-0.06,-0.04, 0.10, 0.12,-0.04,-0.10, 0.02, 0.11,-0.06, 0.03,1.00,-0.11,-0.14,-0.15],
 [-0.17, 0.10,-0.04,-0.13, 0.09,-0.22,-0.39, 0.38,-0.14, 0.13,-0.19, 0.45, 0.09, 0.21,-0.11,1.00, 0.96, 0.69],
 [-0.09, 0.06,-0.09,-0.04, 0.05,-0.18,-0.33, 0.37,-0.12, 0.10,-0.17, 0.42, 0.11, 0.26,-0.14, 0.96,1.00, 0.82],
 [ 0.11,-0.10,-0.16, 0.05, 0.06, 0.07,-0.19, 0.25,-0.08,-0.03,-0.05, 0.35, 0.11, 0.24,-0.15, 0.69, 0.82,1.00],
]
R = pd.DataFrame(M, index=VARS, columns=VARS)

results = {}

# --- 1a. Transcription QA: symmetry check (a real correlation matrix is symmetric)
asym = (R - R.T).abs()
results["transcription_max_asymmetry"] = float(asym.values.max())
print(f"[QA] max |R - R.T| = {asym.values.max():.2f}  (0 = perfectly symmetric transcription)")

# --- 1b. Positive-semi-definite check (rounded matrices can be slightly non-PSD)
eig = np.linalg.eigvalsh(R.values)
results["min_eigenvalue"] = float(eig.min())
print(f"[QA] smallest eigenvalue = {eig.min():.4f}")

# --------------------------------------------------------------------------
# 2. Patterns: strongest pairs, weather-vs-yield
# --------------------------------------------------------------------------
pairs = (R.where(np.triu(np.ones(R.shape), 1).astype(bool)).stack()
           .rename("r").reset_index())
pairs.columns = ["var1", "var2", "r"]
pairs["abs_r"] = pairs["r"].abs()
top_pairs = pairs.sort_values("abs_r", ascending=False).head(15)
top_pairs.to_csv(OUT / "top_correlated_pairs.csv", index=False)
print("\nTop 15 |r| pairs:\n", top_pairs.round(2).to_string(index=False))

yield_r = R["Yield"].drop("Yield").sort_values(key=abs, ascending=False)
yield_r.rename("r_with_yield").to_csv(OUT / "yield_correlations.csv")
print("\nCorrelation with Yield:\n", yield_r.round(2).to_string())

WEATHER = ["Temperature", "Rainfall", "Rh", "Light_Hours", "Light_Intensity", "Photoperiod"]
SOIL = ["Nitrogen", "Phosphorus", "Potassium", "pH", "Fertility", "Soil_Type"]

# --------------------------------------------------------------------------
# 3. Multivariate analysis straight from the matrix
#    standardized betas = Rxx^-1 rxy ;  R^2 = rxy' Rxx^-1 rxy
# --------------------------------------------------------------------------
def std_regression(preds, target="Yield"):
    Rxx = R.loc[preds, preds].values
    rxy = R.loc[preds, target].values
    beta = np.linalg.solve(Rxx, rxy)
    r2 = float(rxy @ beta)
    vif = np.diag(np.linalg.inv(Rxx))
    return pd.DataFrame({"std_beta": beta, "VIF": vif}, index=preds), r2

reg_w, r2_w = std_regression(WEATHER)
reg_s, r2_s = std_regression(SOIL)
reg_all, r2_all = std_regression(WEATHER + SOIL)
results["R2_yield_weather_only"] = round(r2_w, 3)
results["R2_yield_soil_only"] = round(r2_s, 3)
results["R2_yield_weather_plus_soil"] = round(r2_all, 3)
print(f"\nLinear R² (Yield ~ weather)      = {r2_w:.3f}")
print(f"Linear R² (Yield ~ soil)         = {r2_s:.3f}")
print(f"Linear R² (Yield ~ weather+soil) = {r2_all:.3f}")
print("\nWeather-only standardized betas:\n", reg_w.round(3))
reg_w.to_csv(OUT / "weather_yield_std_betas.csv")

# Partial correlation Rainfall–Yield controlling for the other weather vars
def partial_corr(x, y, controls):
    idx = [x, y] + controls
    P = np.linalg.inv(R.loc[idx, idx].values)
    return float(-P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]))

pc_rain = partial_corr("Rainfall", "Yield", ["Temperature", "Rh", "Light_Hours"])
pc_temp = partial_corr("Temperature", "Yield", ["Rainfall", "Rh", "Light_Hours"])
results["partial_r_rainfall_yield"] = round(pc_rain, 3)
results["partial_r_temperature_yield"] = round(pc_temp, 3)
print(f"\nPartial r Rainfall–Yield | Temp,Rh,Light_Hours = {pc_rain:.3f}  (raw {R.loc['Rainfall','Yield']:.2f})")
print(f"Partial r Temperature–Yield | Rain,Rh,Light_Hours = {pc_temp:.3f}  (raw {R.loc['Temperature','Yield']:.2f})")

# Multicollinearity: ratio features
ratio_block = ["N_Ratio", "P_Ratio", "K_Ratio"]
vif_ratio = pd.Series(np.diag(np.linalg.inv(R.loc[ratio_block, ratio_block].values)), index=ratio_block)
results["VIF_ratio_features"] = vif_ratio.round(1).to_dict()
print("\nVIF among N/P/K ratio features:\n", vif_ratio.round(1).to_string())

# --------------------------------------------------------------------------
# 4. Consistency check: claims in the report TEXT vs the Fig. 8 heatmap
# --------------------------------------------------------------------------
claims = [  # (page, text-claim, var1, var2, claimed r)
    (32, "Nitrogen–Potassium", "Nitrogen", "Potassium", 0.75),
    (32, "pH–Potassium", "pH", "Potassium", 0.40),
    (32, "Temperature–Yield", "Temperature", "Yield", 0.46),
    (32, "Rainfall–Yield", "Rainfall", "Yield", -0.23),
    (32, "Light_Intensity–Potassium", "Light_Intensity", "Potassium", 0.58),
    (34, "Soil_Type–Yield", "Soil_Type", "Yield", 0.49),
    (40, "Rainfall–Yield (Sec. 3.3)", "Rainfall", "Yield", -0.48),
]
rows = []
for pg, label, a, b, claimed in claims:
    fig = R.loc[a, b]
    rows.append({"page": pg, "claim": label, "text_r": claimed, "heatmap_r": fig,
                 "diff": round(claimed - fig, 2),
                 "status": "OK" if abs(claimed - fig) <= 0.01 else "MISMATCH",
                 "review_note": ("Section prose conflicts with Fig. 8 matrix; verify against original data" if abs(claimed - fig) > 0.01 else "Consistent")})
cons = pd.DataFrame(rows)
cons.to_csv(OUT / "text_vs_heatmap_consistency.csv", index=False)
print("\nText vs Fig.8 consistency:\n", cons.to_string(index=False))

# --------------------------------------------------------------------------
# 5. Model comparison (Table 4 & 5) – note the PDF labels them "%" but values are fractions
# --------------------------------------------------------------------------
t4 = pd.Series({"GaussianNB": .9955, "LightGBM": .9935, "Random Forest": .9932, "XGBoost": .9928,
                "TabNet": .9923, "GradientBoosting": .9918, "FT-Transformer": .9789}, name="accuracy")
t5 = pd.Series({"VGG16": .975, "VGG": .952, "ResNet50": .938, "CNN": .932}, name="accuracy")
for name, s in (("table4_yield_classifiers", t4), ("table5_disease_classifiers", t5)):
    s.to_csv(OUT / f"{name}.csv")
    results[name] = {"mean": round(s.mean(), 4), "std": round(s.std(ddof=1), 4),
                     "range": round(s.max() - s.min(), 4), "best": s.idxmax(), "worst": s.idxmin()}
    print(f"\n{name}: mean={s.mean():.4f} sd={s.std(ddof=1):.4f} range={s.max()-s.min():.4f}")

# --------------------------------------------------------------------------
# 6. KPI scorecard: Section 1.4 success criteria vs results reported in the PDF
# --------------------------------------------------------------------------
kpi = pd.DataFrame([
 ["Disease detection accuracy", ">90%", "97.8% (p.72 narrative); 97.5% (Table 5); 96.9% (p.47 and p.81/85)", "REPORTED - CONFLICT"],
 ["Yield forecasting R² > 0.85", ">0.85", "Not reported as measured yield-regression result; matrix-derived R²=0.783 is an estimate, not model validation", "NOT EVIDENCED"],
 ["Irrigation prediction error", "within ±10%", "No irrigation result reported", "NOT EVIDENCED"],
 ["Fertilization recommendation accuracy", ">85%", "No result reported", "NOT EVIDENCED"],
 ["Communication reliability", ">=95%", "No measurement reported", "NOT EVIDENCED"],
 ["Data packet loss", "<5%", "No measurement reported", "NOT EVIDENCED"],
 ["Mobile disease-detection time", "<5 s", "78 ms (cls) / 156 ms (cls+seg) on GPU – not end-to-end on mobile", "PARTIAL"],
 ["Dashboard query response", "<2 s", "No measurement reported", "NOT EVIDENCED"],
 ["User satisfaction", ">80%", "No survey result reported", "NOT EVIDENCED"],
 ["Smart-contract reliability", "100%", "No test result reported", "NOT EVIDENCED"],
], columns=["KPI", "Target (Sec.1.4)", "Reported result in PDF", "Status"])
kpi.to_csv(OUT / "kpi_scorecard.csv", index=False)
reported = pd.DataFrame([
 ["Segmentation mean IoU", 0.887], ["Dice coefficient", 0.92], ["Severity vs expert R²", 0.94],
 ["ROC-AUC (min)", 0.976], ["ROC-AUC (max)", 0.995], ["Pesticide use reduction", 0.34],
 ["Scouting labour reduction", 0.67], ["Early detection lead (days, min–max)", "4–7"],
 ["Generalisation drop (other regions)", "4–5%"], ["Peak training accuracy (epoch 8)", 0.965],
], columns=["Reported metric", "Value"])
reported.to_csv(OUT / "reported_metrics.csv", index=False)
print("\nKPI scorecard:\n", kpi[["KPI", "Status"]].to_string(index=False))
print("\nStatus counts:", kpi["Status"].value_counts().to_dict())
results["kpi_status_counts"] = kpi["Status"].value_counts().to_dict()

# --------------------------------------------------------------------------
# 7. Charts
# --------------------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# 7.1 heatmap (re-drawn, clustered order not applied to keep it comparable with the PDF)
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(R.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(VARS))); ax.set_xticklabels(VARS, rotation=90)
ax.set_yticks(range(len(VARS))); ax.set_yticklabels(VARS)
for i in range(len(VARS)):
    for j in range(len(VARS)):
        v = R.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                color="white" if abs(v) > .55 else "black")
fig.colorbar(im, ax=ax, fraction=.046); ax.set_title("Correlation matrix (transcribed from Fig. 8)")
fig.tight_layout(); fig.savefig(CH / "01_correlation_heatmap.png", dpi=160); plt.close(fig)

# 7.2 correlation with yield
fig, ax = plt.subplots(figsize=(8, 6))
s = yield_r.sort_values()
ax.barh(s.index, s.values, color=np.where(s.values >= 0, "#2e7d32", "#c62828"))
for y_, v in enumerate(s.values):
    ax.text(v + (0.01 if v >= 0 else -0.01), y_, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
ax.axvline(0, color="k", lw=.8); ax.set_xlim(-.7, .7)
ax.set_title("Correlation of each variable with Yield"); ax.set_xlabel("Pearson r")
fig.tight_layout(); fig.savefig(CH / "02_correlation_with_yield.png", dpi=160); plt.close(fig)

# 7.3 weather block vs yield + betas
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
w = R.loc[WEATHER, "Yield"].sort_values()
axs[0].barh(w.index, w.values, color=np.where(w.values >= 0, "#2e7d32", "#c62828"))
axs[0].set_title("Weather variables: raw r with Yield"); axs[0].axvline(0, color="k", lw=.8)
b = reg_w["std_beta"].reindex(w.index)
axs[1].barh(b.index, b.values, color="#1565c0")
axs[1].set_title(f"Standardized β (weather-only model, R²={r2_w:.2f})"); axs[1].axvline(0, color="k", lw=.8)
fig.tight_layout(); fig.savefig(CH / "03_weather_vs_yield.png", dpi=160); plt.close(fig)

# 7.4 R² decomposition
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["Weather only", "Soil only", "Weather + Soil"], [r2_w, r2_s, r2_all], color=["#0277bd", "#6d4c41", "#2e7d32"])
for i, v in enumerate([r2_w, r2_s, r2_all]):
    ax.text(i, v + .01, f"{v:.2f}", ha="center")
ax.set_ylabel("Linear R² implied by Fig. 8"); ax.set_ylim(0, 1); ax.set_title("How much yield variance is linearly explained?")
fig.tight_layout(); fig.savefig(CH / "04_r2_decomposition.png", dpi=160); plt.close(fig)

# 7.5 text vs heatmap
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(cons)); wd = .38
ax.bar(x - wd/2, cons["text_r"], wd, label="Stated in text", color="#ef6c00")
ax.bar(x + wd/2, cons["heatmap_r"], wd, label="Fig. 8 heatmap", color="#455a64")
ax.set_xticks(x); ax.set_xticklabels([f"{c}\n(p.{p})" for c, p in zip(cons["claim"], cons["page"])], fontsize=6.5, rotation=0)
ax.axhline(0, color="k", lw=.8); ax.legend(); ax.set_title("Report text vs heatmap: correlation values")
fig.tight_layout(); fig.savefig(CH / "05_text_vs_heatmap.png", dpi=160); plt.close(fig)

# 7.6 model accuracy
fig, axs = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [7, 4]})
for ax, s, t in ((axs[0], t4.sort_values(), "Table 4 – yield-category classifiers"),
                 (axs[1], t5.sort_values(), "Table 5 – disease classifiers")):
    ax.barh(s.index, s.values * 100, color="#2e7d32")
    ax.set_xlim(90, 100.5); ax.set_title(t); ax.set_xlabel("Accuracy (%)  [axis starts at 90%]")
    for y_, v in enumerate(s.values):
        ax.text(v * 100 + .05, y_, f"{v*100:.2f}", va="center", fontsize=8)
fig.tight_layout(); fig.savefig(CH / "06_model_accuracy.png", dpi=160); plt.close(fig)

# 7.7 KPI scorecard
cols = {"MET": "#2e7d32", "PARTIAL": "#f9a825", "NOT EVIDENCED": "#9e9e9e", "REPORTED - CONFLICT": "#c62828"}
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(kpi["KPI"][::-1], [1] * len(kpi), color=[cols[s] for s in kpi["Status"][::-1]])
for y_, s in enumerate(kpi["Status"][::-1]):
    ax.text(.5, y_, s, ha="center", va="center", color="white", fontweight="bold", fontsize=8)
ax.set_xticks([]); ax.set_title("Section 1.4 success criteria – evidence in the PDF")
ax.spines[:].set_visible(False)
fig.tight_layout(); fig.savefig(CH / "07_kpi_scorecard.png", dpi=160); plt.close(fig)

with open(OUT / "results_summary.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
print("\nSaved CSVs, charts/ and results_summary.json in", OUT)
