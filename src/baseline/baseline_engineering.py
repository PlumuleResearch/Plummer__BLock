# =============================================================================
# src/baseline/baseline_engineering.py
#
# Section 31: baseline-first engineering. Each Plummer block is compared
# against ITS OWN historical baseline, never against another asset's
# absolute level (PB-02 is never compared to PB-01's baseline).
#
# For the one-day demo, "baseline" = the earliest GOOD sessions of that
# asset on this day (a placeholder for the eventual multi-week baseline
# window). This is explicitly labelled so it is not mistaken for a mature
# baseline.
# =============================================================================
from __future__ import annotations
import numpy as np
import pandas as pd

BASELINE_KEY_FEATURES = [
    "RMS_Resultant", "X_RMS", "Y_RMS", "Z_RMS",
    "X_Kurtosis", "Y_Kurtosis", "X_CrestFactor",
    "X_1X_Amplitude_g", "Y_1X_Amplitude_g", "X_2X_Amplitude_g", "Y_2X_Amplitude_g",
    "Envelope_RMS_Max", "Envelope_Kurtosis_Max",
    "X_BPFO_Amp", "Y_BPFO_Amp", "X_BPFI_Amp", "Y_BPFI_Amp",
    "Bearing_Temperature_C",
]

# Kurtosis/crest-factor style statistics are mathematically unbounded and
# behave badly as robust-Z inputs from a tiny (n~3) baseline window -- a
# single stray spike can send them to absurd magnitudes even after MAD
# flooring. They remain available as individual diagnostic evidence, but are
# excluded from the summary MaxAbs/MeanAbs anomaly score used to trigger
# health-state escalation (see src/ml/anomaly_detection.py).
STABLE_Z_SUMMARY_FEATURES = [f for f in BASELINE_KEY_FEATURES
                              if ("Kurtosis" not in f and "CrestFactor" not in f)]


def compute_asset_baselines(feat_df: pd.DataFrame, mode: str = "EARLY_DAY_PROXY",
                              n_baseline_sessions: int = 3,
                              baseline_start=None, baseline_end=None,
                              min_sessions_required: int = 20) -> dict:
    """
    Two modes:

    mode="EARLY_DAY_PROXY" (current demo default): baseline = the earliest
    `n_baseline_sessions` GOOD sessions per asset, chronologically. Only
    appropriate for the synthetic one-day demonstration -- NOT a real
    baseline (too few samples, no confirmation the window was actually
    healthy, no control for operating-condition spread).

    mode="CONFIRMED_HEALTHY_WINDOW" (real deployment): baseline = ALL GOOD
    sessions falling within [baseline_start, baseline_end] (inclusive
    Timestamps, e.g. a physically-inspected-and-confirmed-healthy 2-4 week
    window). Raises if fewer than `min_sessions_required` sessions fall in
    that window for a given asset -- refuses to silently build a baseline
    off too little data.
    """
    baselines = {}
    good = feat_df[feat_df["Data_Quality_Flag"] == "GOOD"].copy()
    good = good.sort_values("Timestamp")

    for asset, g in good.groupby("Plummer_Block_ID"):
        if mode == "CONFIRMED_HEALTHY_WINDOW":
            if baseline_start is None or baseline_end is None:
                raise ValueError("CONFIRMED_HEALTHY_WINDOW mode requires baseline_start and baseline_end")
            window = g[(g["Timestamp"] >= pd.Timestamp(baseline_start)) &
                        (g["Timestamp"] <= pd.Timestamp(baseline_end))]
            if len(window) < min_sessions_required:
                raise ValueError(
                    f"{asset}: only {len(window)} GOOD sessions in the confirmed-healthy window "
                    f"[{baseline_start}, {baseline_end}] -- need at least {min_sessions_required}. "
                    f"Refusing to build a baseline off too little data; wait for more sessions or "
                    f"widen the window."
                )
            status = "CONFIRMED_HEALTHY_WINDOW_BASELINE"
            note = (f"Built from {len(window)} GOOD sessions physically confirmed healthy between "
                     f"{baseline_start} and {baseline_end}. Recalibrate periodically as more "
                     f"confirmed-normal data accumulates.")
        else:
            window = g.head(n_baseline_sessions)
            status = "EARLY_DAY_PROXY_BASELINE"
            note = ("Derived from this asset's own earliest GOOD sessions today. "
                     "NOT a mature multi-week baseline -- recalibrate once >=2 weeks "
                     "of verified-normal data exist.")

        stats = {}
        for feat in BASELINE_KEY_FEATURES:
            if feat not in window.columns:
                continue
            vals = window[feat].dropna().astype(float).values
            if len(vals) == 0:
                continue
            med = float(np.median(vals))
            mad_raw = float(np.median(np.abs(vals - med))) * 1.4826  # normal-consistent MAD
            # With only a handful of baseline sessions, MAD can be spuriously
            # near-zero by chance, which would blow up (x-median)/MAD to
            # absurd magnitudes. Floor MAD at a fraction of the feature's own
            # scale so a small early-day sample can't manufacture a false
            # alarm out of numerical noise.
            scale_floor = max(0.05 * abs(med), 1e-6)
            mad = max(mad_raw, scale_floor)
            stats[feat] = {
                "median": med, "mad": mad, "mad_raw": mad_raw,
                "p10": float(np.percentile(vals, 10)) if len(vals) > 1 else med,
                "p90": float(np.percentile(vals, 90)) if len(vals) > 1 else med,
                "n": int(len(vals)),
            }
        baselines[asset] = {
            "status": status,
            "n_sessions_used": int(len(window)),
            "note": note,
            "features": stats,
        }
    return baselines


def add_baseline_deviation_columns(feat_df: pd.DataFrame, baselines: dict) -> pd.DataFrame:
    """Adds *_vs_Baseline (percent change) and *_RobustZ columns for each
    BASELINE_KEY_FEATURES, asset-specific (never cross-asset)."""
    df = feat_df.copy()
    for feat in BASELINE_KEY_FEATURES:
        if feat not in df.columns:
            continue
        # A single missing/None value in one row (e.g. a real sensor with a
        # temperature-channel dropout on one reading, while vibration
        # channels are still fine) silently degrades the WHOLE column from
        # float64 to object dtype once combined with other rows -- which
        # then breaks the vectorized arithmetic below with a cryptic pandas
        # dtype-coercion error rather than a clear "missing value" signal.
        # Coercing explicitly to numeric (turning anything unparseable,
        # including None, into a proper NaN) makes this robust to that.
        df[feat] = pd.to_numeric(df[feat], errors="coerce")
        pct_col = f"{feat}_PctChange_vs_Baseline"
        z_col = f"{feat}_RobustZ_vs_Baseline"
        df[pct_col] = np.nan
        df[z_col] = np.nan
        for asset, base in baselines.items():
            fstats = base["features"].get(feat)
            if fstats is None:
                continue
            mask = df["Plummer_Block_ID"] == asset
            med, mad = fstats["median"], fstats["mad"]
            df.loc[mask, pct_col] = 100.0 * (df.loc[mask, feat] - med) / (abs(med) + 1e-9)
            df.loc[mask, z_col] = (df.loc[mask, feat] - med) / mad
    return df


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.utilities.config import PROJECT_ROOT
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "features", "session_features.csv"), parse_dates=["Timestamp"])
    baselines = compute_asset_baselines(df)
    for asset, b in baselines.items():
        print(asset, "n_baseline_sessions:", b["n_sessions_used"], "RMS_Resultant median:", b["features"].get("RMS_Resultant", {}).get("median"))
    df2 = add_baseline_deviation_columns(df, baselines)
    print(df2[["Measurement_ID", "Plummer_Block_ID", "RMS_Resultant_PctChange_vs_Baseline", "Envelope_RMS_Max_PctChange_vs_Baseline"]].tail(10))
