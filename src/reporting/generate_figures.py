# =============================================================================
# src/reporting/generate_figures.py
#
# Section 51 required-graphs set (representative subset for the one-day
# demo). Every figure carries title/axes/units/asset context.
# =============================================================================
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utilities.config import PROJECT_ROOT, load_config, get_bearing_geometry
from src.features.build_feature_table import load_raw_session
from src.preprocessing.preprocess import preprocess_session
from src.signal_processing.fft_analysis import (one_sided_fft, extract_shaft_orders,
                                                  demonstrate_spectral_leakage, validate_fft_against_manual_dft)
from src.signal_processing.envelope_analysis import envelope_spectrum, bearing_defect_features

FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
ASSET_COLORS = {"PB-01": "#2a7f62", "PB-02": "#c0392b", "PB-03": "#d68910"}


def _save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_raw_waveform(meta_row: pd.Series):
    wf = load_raw_session(meta_row["Raw_File"])
    t = wf["t"][: int(5 * meta_row["Sampling_Frequency_Hz"])]
    n = len(t)
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for ax, key, label, color in zip(axes, ["Ax_g", "Ay_g", "Az_g"], ["X (Horizontal)", "Y (Vertical)", "Z (Axial)"],
                                       ["#1f6feb", "#2a7f62", "#d68910"]):
        ax.plot(t, wf[key][:n], color=color, linewidth=0.6)
        ax.set_ylabel(f"{label}\n(g)")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Raw Triaxial Waveform (first 5 s) -- {meta_row['Plummer_Block_ID']} -- {meta_row['Measurement_ID']}")
    return _save(fig, f"raw_waveform_{meta_row['Plummer_Block_ID']}.png")


def fig_fft_with_orders(meta_row: pd.Series, cfg: dict):
    wf = load_raw_session(meta_row["Raw_File"])
    fs = meta_row["Sampling_Frequency_Hz"]
    proc = preprocess_session(wf, fs=fs)
    spec = one_sided_fft(proc["Ax_g"], fs=fs)
    rpm_mean, rpm_std = float(np.mean(wf["rpm_inst"])), float(np.std(wf["rpm_inst"]))
    orders = extract_shaft_orders(spec["freq"], spec["amp"], rpm_mean, rpm_std, spec["delta_f"])

    fig, ax = plt.subplots(figsize=(10, 5))
    mask = spec["freq"] <= 5
    ax.plot(spec["freq"][mask], spec["amp"][mask], color="#1f6feb", linewidth=0.9)
    for n in range(1, 6):
        target = orders[f"{n}X_hz_target"]
        if target <= 5:
            ax.axvline(target, color="gray", linestyle="--", alpha=0.6)
            ax.text(target, ax.get_ylim()[1] * 0.92, f"{n}X", rotation=90, fontsize=8, va="top")
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Amplitude (g)")
    ax.set_title(f"FFT Spectrum, X-axis, with Shaft-Order Markers (STEADY_SPEED_ORDER_FEATURES)\n"
                 f"{meta_row['Plummer_Block_ID']} -- delta_f={spec['delta_f']:.3f} Hz, RPM={rpm_mean:.2f}")
    ax.grid(alpha=0.3)
    return _save(fig, f"fft_orders_{meta_row['Plummer_Block_ID']}.png")


def fig_envelope_with_bearing_markers(meta_row: pd.Series, cfg: dict):
    wf = load_raw_session(meta_row["Raw_File"])
    fs = meta_row["Sampling_Frequency_Hz"]
    proc = preprocess_session(wf, fs=fs)
    rpm_mean = float(np.mean(wf["rpm_inst"]))
    geo = get_bearing_geometry(cfg)
    bf = geo.frequencies(rpm_mean)
    band = tuple(cfg["envelope_resonance_band_hz"])
    env = envelope_spectrum(proc["Ax_g"], fs=fs, resonance_band_hz=band)

    fig, ax = plt.subplots(figsize=(10, 5))
    mask = env["freq"] <= 15
    ax.plot(env["freq"][mask], env["amp"][mask], color="#c0392b", linewidth=0.9)
    for name, color in [("FTF", "gray"), ("BPFO", "#1f6feb"), ("BPFI", "#2a7f62"), ("BSF", "#d68910")]:
        f0 = bf[name]
        if f0 <= 15:
            ax.axvline(f0, color=color, linestyle="--", alpha=0.7)
            ax.text(f0, ax.get_ylim()[1] * 0.92, name, rotation=90, fontsize=8, color=color, va="top")
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Envelope Amplitude (g)")
    ax.set_title(f"Envelope Spectrum with SYNTHETIC_BEARING_GEOMETRY Markers -- {meta_row['Plummer_Block_ID']}\n"
                 f"Resonance band {band[0]:.0f}-{band[1]:.0f} Hz")
    ax.grid(alpha=0.3)
    return _save(fig, f"envelope_{meta_row['Plummer_Block_ID']}.png")


def fig_within_day_trends(feat_df: pd.DataFrame):
    good = feat_df[feat_df["Data_Quality_Flag"] != "REJECTED"].sort_values("Timestamp")
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=False)
    metrics = [("RMS_Resultant", "RMS Resultant (g)"), ("X_Kurtosis", "X Kurtosis"),
               ("Envelope_RMS_Max", "Envelope RMS (g)"), ("Bearing_Temperature_C", "Bearing Temp (deg C)")]
    for ax, (col, label) in zip(axes, metrics):
        for asset, g in good.groupby("Plummer_Block_ID"):
            ax.plot(g["Timestamp"], g[col], marker="o", label=asset, color=ASSET_COLORS.get(asset))
        ax.set_ylabel(label); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[-1].set_xlabel("Time")
    fig.suptitle("Within-Day Trends by Asset (one-day demo -- not a substitute for multi-week trending)")
    fig.autofmt_xdate()
    return _save(fig, "within_day_trends.png")


def fig_anomaly_and_condition_timeline(anomaly_df: pd.DataFrame, health_df: pd.DataFrame):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
    for asset, g in anomaly_df.sort_values("Timestamp").groupby("Plummer_Block_ID"):
        axes[0].plot(g["Timestamp"], g["Anomaly_Percentile_Global_Ensemble"], marker="o",
                      label=asset, color=ASSET_COLORS.get(asset))
    axes[0].axhline(80, color="gold", linestyle=":", label="OBSERVE")
    axes[0].axhline(92, color="orange", linestyle=":", label="WARNING")
    axes[0].axhline(98, color="red", linestyle=":", label="HIGH_PRIORITY")
    axes[0].set_ylabel("Anomaly Percentile"); axes[0].set_title("Anomaly Score Trend (SYNTHETIC CALIBRATION)")
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)

    state_rank = {"NORMAL": 0, "OBSERVE": 1, "WARNING": 2, "HIGH_PRIORITY_REVIEW": 3}
    for asset, g in health_df.sort_values("Timestamp").groupby("Plummer_Block_ID"):
        ranks = g["Condition_State"].map(state_rank)
        axes[1].step(g["Timestamp"], ranks, where="post", marker="s", label=asset, color=ASSET_COLORS.get(asset))
    axes[1].set_yticks(list(state_rank.values())); axes[1].set_yticklabels(list(state_rank.keys()))
    axes[1].set_title("Condition-State Timeline"); axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
    fig.autofmt_xdate()
    return _save(fig, "anomaly_and_condition_timeline.png")


def fig_feature_correlation_heatmap(feat_df: pd.DataFrame):
    cols = ["RMS_Resultant", "X_RMS", "Y_RMS", "Z_RMS", "X_Kurtosis", "X_CrestFactor",
            "X_1X_Amplitude_g", "X_2X_Amplitude_g", "Envelope_RMS_Max", "Envelope_Kurtosis_Max",
            "X_BPFO_Amp", "X_BPFI_Amp", "Bearing_Temperature_C", "RPM_mean"]
    cols = [c for c in cols if c in feat_df.columns]
    corr = feat_df[cols].corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=8)
    fig.colorbar(im, shrink=0.8)
    ax.set_title("Feature Correlation Heatmap (pilot day, GOOD/WARNING sessions)")
    return _save(fig, "feature_correlation_heatmap.png")


def fig_confusion_matrix(cm: np.ndarray, labels: list[str], best_model: str):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"TRACK B (SIMULATION_ONLY) Confusion Matrix -- {best_model}\nGrouped CV, not IMFA plant performance")
    fig.colorbar(im, shrink=0.8)
    return _save(fig, "track_b_confusion_matrix.png")


def fig_feature_importance(fi: pd.Series, best_model: str):
    fig, ax = plt.subplots(figsize=(8, 7))
    fi.sort_values().plot(kind="barh", ax=ax, color="#1f6feb")
    ax.set_xlabel("Importance"); ax.set_title(f"TRACK B Feature Importance (top 20) -- {best_model}")
    return _save(fig, "track_b_feature_importance.png")


def fig_dft_validation_and_leakage():
    v = validate_fft_against_manual_dft()
    leak = demonstrate_spectral_leakage()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    freq = leak["freq_axis"]
    axes[0].plot(freq, leak["on_bin_rect"], label="Rectangular", color="#1f6feb")
    axes[0].plot(freq, leak["on_bin_hann"], label="Hann", color="#c0392b")
    axes[0].set_title(f"On-bin sine ({leak['f_on_bin']:.2f} Hz): minimal leakage either way")
    axes[0].set_xlim(0, 20); axes[0].legend(); axes[0].set_xlabel("Hz"); axes[0].grid(alpha=0.3)

    axes[1].plot(freq, leak["off_bin_rect"], label="Rectangular (leakage)", color="#1f6feb")
    axes[1].plot(freq, leak["off_bin_hann"], label="Hann (reduced side-lobes)", color="#c0392b")
    axes[1].set_title(f"Off-bin sine ({leak['f_off_bin']:.2f} Hz): leakage demo")
    axes[1].set_xlim(0, 20); axes[1].legend(); axes[1].set_xlabel("Hz"); axes[1].grid(alpha=0.3)
    fig.suptitle(f"DFT/FFT validation: manual DFT vs numpy FFT max|diff|={v['max_abs_diff']:.2e} "
                 f"(tol {v['tolerance']:.2e}) -- PASS={v['pass']}")
    return _save(fig, "dft_fft_validation_and_leakage.png")


def fig_data_quality_summary(feat_df: pd.DataFrame):
    counts = feat_df.groupby(["Plummer_Block_ID", "Data_Quality_Flag"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 5))
    counts.plot(kind="bar", stacked=True, ax=ax,
                 color={"GOOD": "#2a7f62", "WARNING": "#d68910", "REJECTED": "#c0392b"})
    ax.set_ylabel("Session count"); ax.set_title("Data-Quality Summary by Asset (one-day demo, 24 sessions)")
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, "data_quality_summary.png")


def generate_all_figures(feat_df, meta_df, anomaly_df, health_df, cfg, classification_out=None):
    paths = []
    for asset, g in meta_df.groupby("Plummer_Block_ID"):
        good_rows = feat_df[(feat_df["Plummer_Block_ID"] == asset) & (feat_df["Data_Quality_Flag"] == "GOOD")]
        if good_rows.empty:
            continue
        last_id = good_rows.sort_values("Timestamp").iloc[-1]["Measurement_ID"]
        meta_row = g[g["Measurement_ID"] == last_id].iloc[0]
        paths.append(fig_raw_waveform(meta_row))
        paths.append(fig_fft_with_orders(meta_row, cfg))
        paths.append(fig_envelope_with_bearing_markers(meta_row, cfg))

    paths.append(fig_within_day_trends(feat_df))
    paths.append(fig_anomaly_and_condition_timeline(anomaly_df, health_df))
    paths.append(fig_feature_correlation_heatmap(feat_df))
    paths.append(fig_dft_validation_and_leakage())
    paths.append(fig_data_quality_summary(feat_df))

    if classification_out is not None:
        paths.append(fig_confusion_matrix(classification_out["confusion_matrix"], classification_out["classes"],
                                            classification_out["best_model"]))
        if classification_out["feature_importance_top20"] is not None:
            paths.append(fig_feature_importance(classification_out["feature_importance_top20"], classification_out["best_model"]))

    print(f"Generated {len(paths)} figures -> {FIG_DIR}")
    return paths
