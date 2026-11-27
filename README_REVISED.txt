AGRINOVA – revised review package
================================
These files were reviewed against AGRINOVA_FINAL_FINAL.pdf (uploaded by the user).

Files:
- agrinova_analysis.py: analysis based ONLY on values transcribed from Fig. 8 and Tables 4–5 in the report.
- field_data_pipeline.py: separate pipeline intended for actual irrigation/weather CSV or Excel data; raw field data were not included in the ZIP.
- kpi_scorecard.csv: evidence check against the project's Section 1.4 success criteria; disease accuracy values are flagged as conflicting in the PDF.
- text_vs_heatmap_consistency.csv: text-vs-Fig. 8 discrepancy audit.
- other CSVs / results_summary.json: computed outputs from report-transcribed values.
- charts/: regenerated analysis charts.

Important interpretation:
1) Fig. 8 transcription is used as the basis for correlations. Prose conflicts on pH–Potassium (text +0.40 vs Fig. 8 -0.23) and Rainfall–Yield (text -0.23 vs Fig. 8 -0.48); the script flags rather than silently fixes these.
2) R² values (weather 0.445, soil 0.417, combined 0.783) are implied by the rounded correlation matrix, NOT a trained regression model or independent test result.
3) Table 4 and Table 5 are report values; these scripts do not reproduce model training. The disease-accuracy narrative/table/report values differ (97.8%, 97.5%, 96.9%) and are flagged for source clarification.
4) field_data_pipeline.py requires raw irrigation/weather data. It was smoke-tested on a generated synthetic dataset only; that is not evidence of AGRINOVA field performance.

Changes in field_data_pipeline.py:
- MAD=0 handling for outlier robust-z calculations.
- Irrigation/weather join is aggregated to governorate-day and validated one-to-one.
- Rainfall lag analysis uses a calendar-day reindex, so missing days do not masquerade as 1-day lags.
- Irrigation-to-ETo ratio now matches days and uses governorate daily mean irrigation depth rather than summing field rows against a single weather series.
- Kruskal epsilon-squared lower bound is clipped at zero.

Run report-based analysis:
  python agrinova_analysis.py

Run pipeline with real data:
  python field_data_pipeline.py --irrigation irrigation.csv --weather weather.csv --out results_real
