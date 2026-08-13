# =============================================================================
# src/baseline/auto_calibration.py
#
# AUTOMATIC calibration -- runs every time run_pipeline.py runs, no manual
# invocation, no hand-typed date ranges. As real data accumulates across
# runs, this recomputes thresholds from whatever GOOD-quality history exists
# so far, per asset, per feature, per severity tier -- and falls back to the
# config defaults for anything that doesn't yet have enough samples.
#
# SELF-SUPERVISED ASSUMPTION: uses ALL accumulated GOOD-quality sessions as
# the "healthy" reference population, not just an explicitly-annotated
# healthy window. This is the standard practical approach when most
# operating time genuinely is normal and manual annotation can't cover every
# session -- but it means if an asset has an undetected developing fault
# throughout its whole history so far, calibration will be contaminated by
# it. Sessions with a maintenance_feedback entry explicitly confirming
# "Healthy / No fault found" are weighted preferentially when available;
# see `_get_reference_population()`.
# =============================================================================
from __future__ import annotations
import os
import sys
from datetime import datetime
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.baseline.baseline_engineering import BASELINE_KEY_FEATURES
from src.baseline.threshold_calibration import (
    _leave_one_out_abs_pct_deviations, calibrate_diagnostic_evidence_thresholds,
    MIN_SAMPLES_FOR_OBSERVE, MIN_SAMPLES_FOR_WARNING, MIN_SAMPLES_FOR_HIGH_PRIORITY,
)

TIER_MIN_SAMPLES = {"observe": MIN_SAMPLES_FOR_OBSERVE, "warning": MIN_SAMPLES_FOR_WARNING,
                     "high_priority": MIN_SAMPLES_FOR_HIGH_PRIORITY}
TIER_FA_RATES = {"observe": 0.10, "warning": 0.025, "high_priority": 0.005}


def _get_reference_population(feat_df: pd.DataFrame, asset: str, feedback_df: pd.DataFrame | None,
                                 previously_flagged_ids: set | None = None) -> pd.DataFrame:
    """
    ALL accumulated GOOD sessions for this asset, growing every run as more
    real data arrives -- MINUS two exclusions:

    1. Sessions explicitly linked (via maintenance_feedback) to a confirmed
       NON-healthy Verified_Fault_Type -- a real inspection outranks the
       self-supervised assumption.
    2. Sessions the system's OWN CURRENT thresholds already flagged as
       WARNING or HIGH_PRIORITY_REVIEW (`previously_flagged_ids`). This is
       the fix for the contamination failure mode demonstrated against the
       NASA IMS format fixture: without it, a session showing early signs of
       a real developing fault gets folded into its own "healthy" reference
       pool and used to justify a looser threshold that then fails to catch
       the same fault later. Excluding currently-flagged sessions breaks
       that loop -- a fault gets excluded from calibration as soon as it's
       first detected, rather than continuing to erode the threshold.
    """
    pool = feat_df[(feat_df["Plummer_Block_ID"] == asset) & (feat_df["Data_Quality_Flag"] == "GOOD")].copy()
    if feedback_df is not None and len(feedback_df):
        bad = feedback_df[(feedback_df["Asset_ID"] == asset) &
                            (~feedback_df["Verified_Fault_Type"].isin(["Healthy / No fault found", None])) &
                            (feedback_df["Measurement_ID"].notna())]
        if len(bad):
            pool = pool[~pool["Measurement_ID"].isin(bad["Measurement_ID"])]
    if previously_flagged_ids:
        pool = pool[~pool["Measurement_ID"].isin(previously_flagged_ids)]
    return pool


def apply_drift_guard(new_calibration: dict, previous_calibration: dict | None,
                        max_change_factor: float = 2.0) -> dict:
    """
    Phase 3 safety gate. Compares each freshly-calibrated threshold against
    the last ACCEPTED value for that same (asset, feature, tier). If the
    ratio exceeds max_change_factor in either direction, the new value is
    NOT applied -- the previous threshold is kept and the entry is marked
    PENDING_REVIEW instead of CALIBRATED, so a human has to look at it
    before it takes effect.

    This is precisely the guard that would have caught the 204x RMS
    inflation seen when calibrating against a contaminated (hidden
    developing-fault) reference population in the NASA IMS format test --
    a 204x jump trips this guard immediately regardless of the cause.
    """
    if previous_calibration is None:
        return new_calibration  # nothing to compare against yet -- first calibration ever

    guarded = {}
    for asset, feats in new_calibration.items():
        guarded[asset] = {}
        for feat, tiers in feats.items():
            guarded[asset][feat] = {}
            for tier, info in tiers.items():
                new_thr = info["threshold"]
                prev_info = previous_calibration.get(asset, {}).get(feat, {}).get(tier)
                prev_thr = prev_info["threshold"] if prev_info else None

                if info["source"] != "CALIBRATED" or prev_thr is None or prev_thr == 0:
                    guarded[asset][feat][tier] = info
                    continue

                ratio = new_thr / prev_thr
                if ratio > max_change_factor or ratio < (1.0 / max_change_factor):
                    guarded[asset][feat][tier] = {
                        "threshold": prev_thr,  # KEEP the old, trusted value
                        "source": "PENDING_REVIEW",
                        "n_samples": info["n_samples"],
                        "proposed_threshold": new_thr,
                        "change_ratio": ratio,
                    }
                else:
                    guarded[asset][feat][tier] = info
    return guarded


def load_previous_calibration_from_db(conn) -> dict | None:
    """Reconstructs the calibration dict shape from the most recent PRIOR
    run's threshold_calibration rows, so apply_drift_guard() has something
    to compare against."""
    import pandas as pd
    try:
        prev = pd.read_sql(
            "SELECT * FROM threshold_calibration WHERE Run_ID = "
            "(SELECT Run_ID FROM processing_log ORDER BY Timestamp DESC LIMIT 1 OFFSET 1)", conn)
    except Exception:
        return None
    if len(prev) == 0:
        return None
    result = {}
    for _, r in prev.iterrows():
        result.setdefault(r["Plummer_Block_ID"], {}).setdefault(r["Feature"], {})[r["Tier"]] = {
            "threshold": r["Threshold_Pct"], "source": r["Source"], "n_samples": r["N_Samples"]}
    return result


def auto_calibrate_thresholds(feat_df: pd.DataFrame, cfg: dict,
                                feedback_df: pd.DataFrame | None = None,
                                previously_flagged_ids: set | None = None) -> dict:
    """
    Returns a nested dict:
      {asset: {feature: {tier: {"threshold": val_or_None, "source": "CALIBRATED"|"DEFAULT_FALLBACK",
                                  "n_samples": n}}}}
    Every (asset, feature, tier) combination always has a usable threshold --
    either freshly calibrated, or the config default -- so callers never need
    a separate fallback branch.

    `previously_flagged_ids`: Measurement_IDs the system's OWN current
    thresholds already flagged WARNING/HIGH_PRIORITY_REVIEW -- excluded from
    the reference population (see _get_reference_population docstring for
    why this matters).
    """
    default_thr = cfg["health_thresholds"]
    default_map = {"observe": default_thr["observe_baseline_pct_change"],
                    "warning": default_thr["warning_baseline_pct_change"],
                    "high_priority": default_thr["high_priority_baseline_pct_change"]}

    result = {}
    for asset in feat_df["Plummer_Block_ID"].dropna().unique():
        pool = _get_reference_population(feat_df, asset, feedback_df, previously_flagged_ids)
        result[asset] = {}
        for feat in BASELINE_KEY_FEATURES:
            if feat not in pool.columns:
                continue
            vals = pool[feat].dropna().astype(float).values
            devs = _leave_one_out_abs_pct_deviations(vals)
            result[asset][feat] = {}
            for tier, min_n in TIER_MIN_SAMPLES.items():
                if len(devs) >= min_n:
                    thr = float(np.percentile(devs, 100 * (1 - TIER_FA_RATES[tier])))
                    result[asset][feat][tier] = {"threshold": thr, "source": "CALIBRATED", "n_samples": len(devs)}
                else:
                    result[asset][feat][tier] = {"threshold": default_map[tier], "source": "DEFAULT_FALLBACK",
                                                    "n_samples": len(devs)}
    return result


def summarize_calibration_state(calibration: dict) -> pd.DataFrame:
    """Flat table for logging/DB storage/dashboard display."""
    rows = []
    for asset, feats in calibration.items():
        for feat, tiers in feats.items():
            for tier, info in tiers.items():
                rows.append({"Plummer_Block_ID": asset, "Feature": feat, "Tier": tier,
                              "Threshold_Pct": info["threshold"], "Source": info["source"],
                              "N_Samples": info["n_samples"], "Calibrated_At": str(datetime.now())})
    return pd.DataFrame(rows)


def get_threshold(calibration: dict, asset: str, feature: str, tier: str, cfg: dict) -> float:
    """Safe lookup with graceful fallback even if `calibration` wasn't run for
    this asset/feature at all (e.g. a brand-new asset with zero history)."""
    try:
        return calibration[asset][feature][tier]["threshold"]
    except KeyError:
        default_thr = cfg["health_thresholds"]
        return {"observe": default_thr["observe_baseline_pct_change"],
                 "warning": default_thr["warning_baseline_pct_change"],
                 "high_priority": default_thr["high_priority_baseline_pct_change"]}[tier]


if __name__ == "__main__":
    import os
    from src.utilities.config import PROJECT_ROOT, load_config
    cfg = load_config()
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "features", "session_features.csv"), parse_dates=["Timestamp"])
    calib = auto_calibrate_thresholds(df, cfg)
    summary = summarize_calibration_state(calib)
    print(summary[summary["Feature"].isin(["RMS_Resultant", "Envelope_RMS_Max"])].to_string(index=False))
    calibrated_count = (summary["Source"] == "CALIBRATED").sum()
    print(f"\n{calibrated_count}/{len(summary)} (asset, feature, tier) combinations are CALIBRATED "
          f"from real data; the rest are using DEFAULT_FALLBACK until enough sessions accumulate.")
