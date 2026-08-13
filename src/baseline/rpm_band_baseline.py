# =============================================================================
# src/baseline/rpm_band_baseline.py
#
# RPM-band-scaled baseline -- the "operating condition normalization" piece
# (Section 32 of the original brief) flagged as missing from the very start
# of this project and never built until now.
#
# WHY THIS MATTERS: comparing a reading taken at 29 rpm against a pooled
# baseline built from readings mostly taken at 27 rpm can produce a false
# alarm purely from the RPM difference, not from any real condition change.
# Binning by RPM band means each reading is compared only against history
# from a similar operating state.
#
# In THIS project's synthetic one-day demo, RPM barely varies (~27-29 rpm),
# so this mostly won't change anything visible today -- but real plant RPM
# could vary more (load changes, etc.), and the architecture needs to be
# ready for that rather than silently pooling different operating states
# together, which is exactly the failure mode this module exists to avoid.
# =============================================================================
from __future__ import annotations
import numpy as np
import pandas as pd

from src.baseline.baseline_engineering import BASELINE_KEY_FEATURES

DEFAULT_BAND_WIDTH_RPM = 2.0
DEFAULT_MIN_SAMPLES_PER_BAND = 5


def assign_rpm_band(rpm: float, band_width_rpm: float = DEFAULT_BAND_WIDTH_RPM) -> float:
    """Bins an RPM value to the center of its band, e.g. 28.3 rpm with a
    2 rpm band width -> band 28.0."""
    return round(rpm / band_width_rpm) * band_width_rpm


def compute_rpm_band_baselines(feat_df: pd.DataFrame, band_width_rpm: float = DEFAULT_BAND_WIDTH_RPM,
                                  min_samples_per_band: int = DEFAULT_MIN_SAMPLES_PER_BAND) -> dict:
    """
    Returns {asset: {rpm_band: {feature: {median, mad, n}}}} PLUS a
    '_pooled' fallback per asset (ignoring RPM band) for use when a
    specific band doesn't yet have enough samples -- this is deliberately
    a graceful degrade, not a hard requirement, so the system stays usable
    while RPM-band history is still thin.
    """
    good = feat_df[feat_df["Data_Quality_Flag"] == "GOOD"].copy()
    good["RPM_Band"] = good["RPM_mean"].apply(lambda r: assign_rpm_band(r, band_width_rpm))

    result = {}
    for asset, g_asset in good.groupby("Plummer_Block_ID"):
        result[asset] = {"_band_width_rpm": band_width_rpm, "_pooled": _compute_stats(g_asset), "_bands": {}}
        for band, g_band in g_asset.groupby("RPM_Band"):
            if len(g_band) >= min_samples_per_band:
                result[asset]["_bands"][band] = _compute_stats(g_band)
    return result


def _compute_stats(g: pd.DataFrame) -> dict:
    stats = {}
    for feat in BASELINE_KEY_FEATURES:
        if feat not in g.columns:
            continue
        vals = pd.to_numeric(g[feat], errors="coerce").dropna().values
        if len(vals) == 0:
            continue
        med = float(np.median(vals))
        mad_raw = float(np.median(np.abs(vals - med))) * 1.4826
        mad = max(mad_raw, max(0.05 * abs(med), 1e-6))
        stats[feat] = {"median": med, "mad": mad, "n": int(len(vals))}
    return stats


def get_rpm_aware_baseline_stats(rpm_baselines: dict, asset: str, rpm: float, feature: str,
                                    band_width_rpm: float = DEFAULT_BAND_WIDTH_RPM) -> dict | None:
    """
    Looks up the RPM-band-specific baseline for this reading if enough
    band-specific history exists; otherwise falls back to the asset's
    pooled (RPM-agnostic) baseline. Never raises -- returns None only if
    neither exists.
    """
    if asset not in rpm_baselines:
        return None
    band = assign_rpm_band(rpm, band_width_rpm)
    band_stats = rpm_baselines[asset]["_bands"].get(band, {})
    if feature in band_stats:
        return {**band_stats[feature], "source": f"RPM_BAND_{band:.0f}"}
    pooled_stats = rpm_baselines[asset]["_pooled"].get(feature)
    if pooled_stats:
        return {**pooled_stats, "source": "POOLED_FALLBACK"}
    return None


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.utilities.config import PROJECT_ROOT
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "features", "session_features.csv"), parse_dates=["Timestamp"])
    rpm_baselines = compute_rpm_band_baselines(df)
    for asset, data in rpm_baselines.items():
        print(f"{asset}: {len(data['_bands'])} RPM band(s) with enough samples, "
              f"pooled fallback has {len(data['_pooled'])} features")
        for band in data["_bands"]:
            print(f"   band {band} rpm: n={data['_bands'][band].get('RMS_Resultant', {}).get('n', '?')}")
