# =============================================================================
# src/reporting/report_generator.py
# Generates the markdown deliverables (Sections 22/59/60/61) from the
# already-computed pipeline outputs.
# =============================================================================
from __future__ import annotations
import os
import sys
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utilities.config import PROJECT_ROOT

REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")


DATA_DICTIONARY = [
    ("X_RMS / Y_RMS / Z_RMS", "sqrt(mean(x^2))", "g", "Overall vibration energy per axis; primary severity indicator."),
    ("RMS_Resultant", "sqrt(RMS_X^2+RMS_Y^2+RMS_Z^2)", "g", "Combined triaxial severity."),
    ("X/Y/Z_CrestFactor", "peak / RMS", "-", "Sensitive to impulsive behaviour (bearing/looseness)."),
    ("X/Y/Z_Kurtosis", "4th standardized moment (Fisher)", "-", "Impulsiveness; rises sharply with bearing defects or spikes."),
    ("X/Y/Z_1X..5X_Amplitude_g", "Peak spectral amplitude near n*fr (avg-RPM basis)", "g",
     "STEADY_SPEED_ORDER_FEATURES -- shaft-order diagnostic evidence (imbalance/misalignment/looseness)."),
    ("Envelope_RMS_Max", "RMS of band-passed + Hilbert-enveloped signal, max(X,Y)", "g",
     "Bearing-impact energy indicator."),
    ("Envelope_Kurtosis_Max", "Kurtosis of envelope waveform, max(X,Y)", "-", "Impulsiveness of bearing-impact energy."),
    ("X/Y_BPFO_Amp, BPFI_Amp, BSF_Amp, FTF_Amp", "Envelope-spectrum amplitude near synthetic bearing characteristic frequency",
     "g", "Bearing-defect-specific diagnostic evidence (SYNTHETIC_BEARING_GEOMETRY only)."),
    ("*_LowBand_Energy / MidBand_Energy / HighBand_Energy", "Sum(amplitude^2) within a defined band", "g^2",
     "Broadband energy distribution; documented band boundaries (project.yaml)."),
    ("Spectral_Centroid_Hz", "sum(f*A)/sum(A)", "Hz", "'Center of mass' of the spectrum; shifts with fault energy."),
    ("Spectral_Entropy", "-sum(p*log2 p), p=power spectrum normalized", "-", "Spectral disorder / peakiness indicator."),
    ("*_PctChange_vs_Baseline", "100*(x-median_baseline)/|median_baseline|", "%", "Deviation from this asset's OWN baseline."),
    ("*_RobustZ_vs_Baseline", "(x-median_baseline)/MAD_baseline (MAD floored)", "-", "Robust standardized deviation from own baseline."),
    ("Anomaly_Percentile_Global_Ensemble", "Average of IsolationForest and PCA-reconstruction-error percentiles vs Track-B healthy reference",
     "0-100", "SYNTHETIC CALIBRATION ONLY global anomaly indicator."),
    ("RobustZ_MaxAbs_LocalBaseline", "max(|RobustZ|) over stable amplitude/energy/temperature features", "-",
     "LOCAL (asset-own-baseline) anomaly indicator."),
    ("Demo_Condition_Index_0_100", "= Anomaly_Percentile_Global_Ensemble", "0-100",
     "Illustrative index only. NOT a Validated_Health_Index."),
]


def write_data_dictionary():
    df = pd.DataFrame(DATA_DICTIONARY, columns=["Feature", "Formula/Method", "Unit", "Interpretation"])
    path = os.path.join(REPORTS_DIR, "data_dictionary.csv")
    df.to_csv(path, index=False)
    return path


def write_research_basis():
    text = f"""# Research Basis (reports/research_basis.md)

Generated {datetime.now().strftime('%Y-%m-%d')}. Summarizes the standards/practices
consulted and the reasoning behind each significant modelling choice made in this
pipeline. Kept intentionally concise; extend as real-plant validation proceeds.

## 1. ISO 20816 series (vibration severity evaluation)
ISO 20816-3's numerical severity-zone tables are defined for specific machine
classes and speed ranges. The bucket-elevator head shaft in this project operates
at ~27.7 rpm (fr ~ 0.46 Hz), well below the operating-speed range those tables
were built around. **We do not apply a Green/Yellow/Red zone.** `ISO_Applicability_Status`
is set to `CONTEXT_ONLY` in `config/project.yaml` until a machine-class-appropriate,
directly-applicable numerical standard is confirmed. Asset-specific baseline and
trend criteria are used instead.

## 2. Low-speed machinery / order analysis
At fr ~ 0.46 Hz, a short acquisition window captures too few shaft revolutions for
credible 1X diagnostics. We require >= 30 revolutions in-window (engineering
default; SKF and NI order-analysis literature commonly recommend tens of
revolutions minimum for stable low-order estimates at low speed), which at
27.7 rpm implies >= ~65 s; we use 75 s. `Insufficient_Revolutions_Flag` is
computed per session and any session with real plant data below this bar should
have its 1X/2X confidence explicitly downgraded.

## 3. FFT / windowing / leakage
Standard Hann windowing with coherent-gain correction is used for one-sided FFT
amplitude. Rectangular vs Hann leakage is demonstrated in
`reports/figures/dft_fft_validation_and_leakage.png` using an on-bin and an
off-bin test tone -- this validates the implementation, it is not a production
feature.

## 4. Envelope / Hilbert analysis for bearing diagnostics
Standard approach: band-pass around a resonance region -> Hilbert transform ->
|analytic signal| -> FFT of the envelope. The resonance band
(`envelope_resonance_band_hz` in config) is configurable; for the synthetic data
it matches the known simulated resonance carrier, which doubles as a validation
check (`tests/test_signal_processing.py::test_envelope_recovers_bpfo`).

## 5. Bearing characteristic frequencies
Standard rolling-element formulas (FTF/BPFO/BPFI/BSF) implemented and
unit-tested. **Real plant bearing geometry is UNKNOWN / TO BE MEASURED.** All
current BPFO/BPFI/BSF/FTF values are computed from `SYNTHETIC_BEARING_GEOMETRY`
and must never be presented as the real installed bearing's characteristic
frequencies.

## 6. Anomaly detection
Isolation Forest and PCA-reconstruction-error are well-established
unsupervised approaches for tabular condition-monitoring features; both are
validated (not "declared best") by comparing their agreement and by checking
detection behaviour against the known synthetic fault-severity ramp. A robust
(median/MAD) per-asset Z-score provides a simple, highly interpretable local
counterpart, so the simplest defensible method is tried before adding
complexity.

## 7. Supervised classification (TRACK B only)
Logistic Regression, Random Forest, SVM and XGBoost are compared with
Stratified **Group** K-Fold cross-validation (grouped by virtual asset) to
prevent within-asset session leakage. Results describe the synthetic
fault-bank benchmark ONLY and are never presented as IMFA plant performance.

## 8. Limitations acknowledged
- No tachometer/encoder -> STEADY_SPEED_ORDER_FEATURES, not true order tracking.
- No platform/structural reference channel -> structural-vibration hypotheses are
  flagged INSUFFICIENT_REFERENCE_DATA, never confirmed or excluded.
- Baseline is an EARLY_DAY_PROXY built from ~3 sessions of a single day, not the
  mature multi-week baseline the full pilot design calls for.
"""
    path = os.path.join(REPORTS_DIR, "research_basis.md")
    with open(path, "w") as f:
        f.write(text)
    return path


def write_executive_summary(health_df: pd.DataFrame, maint_df: pd.DataFrame, meta_df: pd.DataFrame):
    lines = ["# PLUMULE VIBINSIGHT(TM) -- Executive Summary",
              f"_Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
              "",
              "**This is a one-day SOFTWARE DEMONSTRATION run on SIMULATED data.** "
              "No real plant measurements were used. It exists to prove the full "
              "pipeline -- data in, analysis out -- works end to end before real "
              "sensor data arrives.",
              "",
              "## What was monitored",
              "Three Plummer blocks (PB-01, PB-02, PB-03) on the bucket-elevator head "
              "shaft, which turns at roughly 27.7 rpm -- unusually slow for vibration "
              "monitoring, which shapes several of the engineering choices below.",
              "",
              "## What the system analyses",
              "For every measurement: raw vibration is checked for data-quality problems, "
              "then broken down into time-domain statistics, a frequency spectrum, and a "
              "bearing-impact 'envelope' signal. Each asset's readings are compared "
              "against its own history (not against the other two blocks), and an "
              "anomaly-detection model flags readings that look different from a broad "
              "reference of normal operation.",
              "",
              "## What the result means today",
              "",
              ]
    latest = health_df.sort_values("Timestamp").groupby("Plummer_Block_ID").tail(1)
    for _, r in latest.iterrows():
        lines.append(f"- **{r['Plummer_Block_ID']}**: {r['Condition_State']} "
                      f"(most recent reading, {pd.to_datetime(r['Timestamp']).strftime('%H:%M')}). "
                      f"Probable mechanism (pattern-level, not confirmed): {r['Probable_Mechanism']}.")
    lines += ["",
              "## Which assets need attention, and why",
              "PB-02 and PB-03 show readings that increasingly diverge from their own "
              "morning baseline across the simulated day -- PB-02 in a pattern consistent "
              "with a developing bearing condition, PB-03 in a pattern consistent with "
              "misalignment. **These patterns were deliberately built into the synthetic "
              "data to exercise the pipeline; they say nothing about the real PB-01/02/03.**",
              "",
              "## What maintenance is recommended",
              ]
    for asset, g in maint_df.sort_values("Timestamp").groupby("Plummer_Block_ID"):
        last = g.iloc[-1]
        lines.append(f"- **{asset}**: {last['Recommended_Actions'].split(' | ')[0]}")
    lines += ["",
              "## What is still synthetic",
              "- All vibration data, RPM and temperature today are simulated.",
              "- Bearing geometry (used for the bearing-frequency markers) is an assumed "
              "placeholder, not the real installed bearing.",
              "- The baseline is built from a few hours of one day, not the multi-week "
              "baseline the full pilot calls for.",
              "- No platform/structural reference sensor exists yet, so the system cannot "
              "yet rule structural vibration in or out.",
              "",
              "## What changes once real plant data arrive",
              "The same code runs unchanged. Real RPM/Temperature/X/Y/Z readings replace "
              "the simulated ones, the baseline rebuilds from real early sessions, and "
              "every 'SYNTHETIC'/'SIMULATION-ONLY' label is replaced by a verified one as "
              "confirming information (bearing geometry, inspection findings) becomes "
              "available.",
              ]
    path = os.path.join(REPORTS_DIR, "executive_summary.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


def write_asset_condition_reports(feat_df, health_df, maint_df, anomaly_df, baselines, meta_df):
    paths = []
    for asset in sorted(feat_df["Plummer_Block_ID"].unique()):
        fdf = feat_df[feat_df["Plummer_Block_ID"] == asset].sort_values("Timestamp")
        hdf = health_df[health_df["Plummer_Block_ID"] == asset].sort_values("Timestamp")
        mdf = maint_df[maint_df["Plummer_Block_ID"] == asset].sort_values("Timestamp")
        latest_f = fdf.iloc[-1]
        latest_h = hdf.iloc[-1] if len(hdf) else None
        latest_m = mdf.iloc[-1] if len(mdf) else None
        base = baselines.get(asset, {})

        lines = [f"# {asset} Condition Report", f"_Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
                 "", "**SIMULATED DATA -- ONE-DAY SOFTWARE DEMONSTRATION, NOT A REAL CONDITION FINDING**", "",
                 "## Current status (latest session)",
                 f"- Measurement: `{latest_f['Measurement_ID']}` at {latest_f['Timestamp']}",
                 f"- Data quality: {latest_f['Data_Quality_Flag']} ({latest_f.get('Data_Quality_Reasons','')})",
                 f"- RPM: {latest_f.get('RPM_mean', float('nan')):.2f} (std {latest_f.get('RPM_std', float('nan')):.2f})",
                 f"- Bearing temperature: {latest_f.get('Bearing_Temperature_C', float('nan')):.1f} degC",
                 ""]
        if latest_h is not None:
            lines += ["## Health assessment",
                      f"- Condition state: **{latest_h['Condition_State']}**",
                      f"- Demo condition index (0-100, SIMULATION-ONLY calibration): {latest_h['Demo_Condition_Index_0_100']:.1f}",
                      f"- Probable mechanism: {latest_h['Probable_Mechanism']} (confidence: {latest_h['Mechanism_Confidence']})",
                      f"- Evidence for: {latest_h['Evidence_For'] or '(none above threshold)'}",
                      f"- Evidence against / caveats: {latest_h['Evidence_Against']}",
                      f"- Notes: {latest_h['Confidence_Note']}", ""]
        lines += ["## Vibration summary",
                  f"- RMS resultant: {latest_f.get('RMS_Resultant', float('nan')):.4f} g "
                  f"({latest_f.get('RMS_Resultant_PctChange_vs_Baseline', float('nan')):+.0f}% vs own baseline)",
                  f"- X 1X amplitude: {latest_f.get('X_1X_Amplitude_g', float('nan')):.5f} g",
                  f"- X 2X amplitude: {latest_f.get('X_2X_Amplitude_g', float('nan')):.5f} g",
                  f"- Envelope RMS (bearing-impact energy, max of X/Y): {latest_f.get('Envelope_RMS_Max', float('nan')):.5f} g",
                  ""]
        lines += [f"## Baseline ({base.get('status', 'N/A')})",
                  f"- Built from {base.get('n_sessions_used', 'N/A')} earliest GOOD sessions today.",
                  f"- {base.get('note', '')}", ""]
        if latest_m is not None:
            lines += ["## Maintenance recommendation",
                      f"- {latest_m['Recommended_Actions'].replace(' | ', chr(10) + '- ')}",
                      f"- Reason: {latest_m['Reason']}", ""]
        lines += ["## Supporting figures",
                  f"- `reports/figures/raw_waveform_{asset}.png`",
                  f"- `reports/figures/fft_orders_{asset}.png`",
                  f"- `reports/figures/envelope_{asset}.png`",
                  "- `reports/figures/within_day_trends.png`",
                  "- `reports/figures/anomaly_and_condition_timeline.png`", ""]

        path = os.path.join(REPORTS_DIR, "asset_reports", f"{asset}_condition_report.md")
        with open(path, "w") as f:
            f.write("\n".join(lines))
        paths.append(path)
    return paths


def write_final_engineering_report(feat_df, health_df, maint_df, anomaly_df, baselines, meta_df,
                                     classification_out, cfg):
    n_sessions = len(meta_df)
    n_good = (feat_df["Data_Quality_Flag"] == "GOOD").sum()
    n_warning = (feat_df["Data_Quality_Flag"] == "WARNING").sum()
    n_rejected = (feat_df["Data_Quality_Flag"] == "REJECTED").sum()

    lines = [
        "# PLUMULE VIBINSIGHT(TM) -- Final Engineering Report (One-Day Demonstration Run)",
        f"_Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}_", "",
        "**STATUS: SIMULATION_ONLY. This run analyses one day of physics-based "
        "synthetic data (RPM, Bearing_Temperature_C, Ax/Ay/Az only -- the confirmed "
        "real data contract). No real IMFA plant measurements were used.**", "",
        "## 1. Executive Summary", "See `reports/executive_summary.md`.", "",
        "## 2. Project Objective",
        "Establish a repeatable, asset-specific baseline vibration signature for PB-01, "
        "PB-02 and PB-03 and demonstrate the complete signal-processing / feature-"
        "engineering / ML / health-assessment / maintenance-recommendation pipeline "
        "end-to-end before real sensor data arrives.", "",
        "## 3. Machine Context",
        f"- Motor power (ENGINEERING_PRIOR): {cfg['machine']['motor_power_kw']} kW",
        f"- Motor speed (ENGINEERING_PRIOR): {cfg['machine']['motor_speed_rpm']} rpm",
        f"- Gearbox ratio (ENGINEERING_PRIOR): {cfg['machine']['gearbox_ratio']}:1",
        f"- Head-shaft speed (ENGINEERING_PRIOR): {cfg['machine']['head_shaft_rpm_nominal']:.2f} rpm "
        f"(fr = {cfg['machine']['head_shaft_rpm_nominal']/60:.4f} Hz)",
        "- This is a VERY LOW SPEED shaft; acquisition duration and order-analysis "
        "strategy are built around this (see `reports/research_basis.md`).", "",
        "## 4. Real Data Contract",
        "Confirmed available from the real system: **RPM, Bearing_Temperature_C, "
        "Ax_g, Ay_g, Az_g only.** No tachometer/encoder, no platform/structural "
        "reference channel, no confirmed bearing geometry. Every module in this "
        "pipeline is written against this reduced contract; richer analyses "
        "(true order tracking, coherence-based structural discrimination) are "
        "explicitly labelled unavailable rather than approximated silently.", "",
        "## 5. Data Quality",
        f"- {n_sessions} sessions generated today (8 per asset x 3 assets).",
        f"- GOOD: {n_good}, WARNING: {n_warning}, REJECTED: {n_rejected}.",
        "- REJECTED sessions are excluded from baseline/anomaly/health assessment.",
        "- See `reports/figures/data_quality_summary.png`.", "",
        "## 6. Signal Processing", "",
        "### 6.1 FFT / order analysis",
        "One-sided FFT with Hann coherent-gain correction. DFT/FFT implementation "
        "validated against a manual DFT (see `reports/figures/dft_fft_validation_and_leakage.png`). "
        "1X-5X amplitudes are STEADY_SPEED_ORDER_FEATURES (average-RPM basis) -- "
        "explicitly NOT true angular order tracking, because no tachometer exists "
        "in the real data contract.", "",
        "### 6.2 Envelope / bearing diagnostics",
        "Band-pass (configurable resonance band) -> Hilbert transform -> envelope -> "
        "FFT of envelope -> match against SYNTHETIC_BEARING_GEOMETRY BPFO/BPFI/BSF/FTF. "
        "Validated: the envelope spectrum recovers the simulated outer-race defect "
        "frequency with a peak far above the noise floor "
        "(`tests/test_signal_processing.py::test_envelope_recovers_bpfo`).", "",
        "## 7. Baseline Engineering",
    ]
    for asset, b in baselines.items():
        lines.append(f"- **{asset}**: {b['status']}, {b['n_sessions_used']} sessions. {b['note']}")
    lines += ["", "## 8. Anomaly Detection (TRACK A)",
              "Ensemble of robust per-asset Z-score (local evidence) + Isolation Forest "
              "+ PCA reconstruction error (both trained on a held-out split of the "
              "TRACK B synthetic-healthy population and calibrated to a percentile "
              "scale on a separate calibration split -- SYNTHETIC CALIBRATION ONLY).",
              "", "## 9. Supervised Classification (TRACK B -- SIMULATION_ONLY benchmark)"]
    if classification_out:
        lines.append(f"- {classification_out['n_samples']} synthetic samples, "
                      f"{classification_out['n_classes']} fault classes, grouped (leakage-safe) cross-validation.")
        lines.append("")
        lines.append("| Model | Balanced Accuracy | F1 (macro) |")
        lines.append("|---|---|---|")
        for name, m in classification_out["model_comparison"].items():
            lines.append(f"| {name} | {m['balanced_accuracy']:.3f} | {m['f1_macro']:.3f} |")
        lines.append("")
        lines.append(f"Best model: **{classification_out['best_model']}**. "
                      "**This performance describes the synthetic fault-bank benchmark ONLY "
                      "and must never be presented as IMFA plant performance.**")
        lines.append("See `reports/figures/track_b_confusion_matrix.png` and "
                      "`reports/figures/track_b_feature_importance.png`.")
    lines += ["", "## 10. Equipment Health Assessment",
              "Condition_State fuses data quality, per-asset baseline deviation, the "
              "anomaly ensemble, and frequency/envelope evidence -- never a single ML "
              "score alone. See per-asset reports in `reports/asset_reports/`.", "",
              "## 11. Maintenance Recommendations",
              "Deterministic, evidence-linked recommendations per Condition_State + "
              "probable mechanism (`src/maintenance/maintenance_engine.py`). See "
              "`reports/asset_reports/` and the client-facing table below.", "",
              "## 12. Client-Facing Equipment Health Table", ""]

    latest_h = health_df.sort_values("Timestamp").groupby("Plummer_Block_ID").tail(1)
    latest_f = feat_df.sort_values("Timestamp").groupby("Plummer_Block_ID").tail(1).set_index("Plummer_Block_ID")
    lines.append("| Asset | Data Quality | RPM | Temp (degC) | Condition State | Probable Mechanism | Demo Index |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in latest_h.iterrows():
        f = latest_f.loc[r["Plummer_Block_ID"]]
        lines.append(f"| {r['Plummer_Block_ID']} | {f['Data_Quality_Flag']} | {f['RPM_mean']:.1f} | "
                      f"{f['Bearing_Temperature_C']:.1f} | {r['Condition_State']} | {r['Probable_Mechanism']} | "
                      f"{r['Demo_Condition_Index_0_100']:.0f} |")

    lines += ["", "## 13. Validation and Data-Leakage Prevention",
              "- No random splitting of windows from the same measurement.",
              "- TRACK B cross-validation is grouped by virtual asset (StratifiedGroupKFold).",
              "- TRACK A anomaly-ensemble reference population is split train/calibration "
              "by virtual asset (GroupShuffleSplit) before any percentile is computed.",
              "- TRACK A (real pilot) and TRACK B (synthetic fault bank) are never mixed.",
              "", "## 14. Limitations",
              "- One day of data; no multi-week trend, no confirmed RUL basis.",
              "- Bearing geometry is synthetic/unconfirmed.",
              "- No platform/structural reference channel.",
              "- Health-threshold calibration is SYNTHETIC CALIBRATION ONLY.",
              "", "## 15. Migration to Real Plant Data",
              "See `data/real_plant/README_REAL_DATA_SCHEMA.md`. No analytical code "
              "changes are required -- only the data source.",
              "", "## 16. Conclusions",
              "The complete pipeline (raw -> quality -> preprocessing -> FFT/order/"
              "envelope -> features -> baseline -> anomaly -> health -> maintenance -> "
              "dashboard -> reports) executes end-to-end on physics-based synthetic "
              "data respecting the confirmed real-world data contract. It is ready to "
              "be pointed at real plant CSV/NPZ data via the ingestion adapter without "
              "further code changes."]

    path = os.path.join(REPORTS_DIR, "final_engineering_report.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path
