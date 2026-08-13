# =============================================================================
# src/baseline/threshold_calibration.py
#
# Replaces GUESSED thresholds (25%, 60%, 120%, kurtosis>3.0, etc. -- see
# reports/thumb_rule_sheet.md) with thresholds CALCULATED from the actual
# observed spread of real confirmed-healthy data.
#
# METHOD: leave-one-out empirical percentiles.
# For each session in a confirmed-healthy population, compute how much it
# deviates from the OTHER sessions' baseline (not its own -- that would be
# circular). Pooling this across every healthy session gives an empirical
# picture of "how much do genuinely healthy readings naturally wobble."
# A threshold is then just: the deviation level that only X% of genuinely
# healthy sessions would cross.
#
# WHAT THIS DOES NOT DECIDE FOR YOU: the false-alarm rate (X%) itself is a
# human/business choice -- how many false alarms per month is acceptable is
# a policy decision, not a statistical fact. This script computes the
# CONSEQUENCE of a chosen rate, it does not choose the rate.
#
# WHAT THIS NEEDS TO BE TRUSTWORTHY: enough real samples. Leave-one-out
# percentiles at the 99.5th percentile from 7 samples are noise, not
# calibration -- see MIN_SAMPLES_FOR_* constants below.
# =============================================================================
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.baseline.baseline_engineering import BASELINE_KEY_FEATURES

# Below these sample counts, a percentile estimate at that tail is considered
# unreliable and calibration will refuse (raise) rather than silently return
# a noisy number dressed up as "calibrated."
MIN_SAMPLES_FOR_OBSERVE = 15    # 90th percentile needs some data to be stable
MIN_SAMPLES_FOR_WARNING = 40    # 97.5th percentile needs more
MIN_SAMPLES_FOR_HIGH_PRIORITY = 200  # 99.5th percentile needs a lot more

DIAGNOSTIC_EVIDENCE_FEATURES = {
    "radial_1x": ["X_1X_Amplitude_g", "Y_1X_Amplitude_g"],
    "radial_2x": ["X_2X_Amplitude_g", "Y_2X_Amplitude_g"],
    "axial_rms": ["Z_RMS"],
    "envelope": ["Envelope_RMS_Max"],
}


def _leave_one_out_abs_pct_deviations(healthy_values: np.ndarray) -> np.ndarray:
    """
    For each sample, compute |% deviation| from the median of ALL OTHER
    samples (not itself -- avoids the circularity of comparing a point to a
    baseline that includes that same point).
    """
    n = len(healthy_values)
    if n < 3:
        return np.array([])
    devs = np.empty(n)
    for i in range(n):
        rest = np.delete(healthy_values, i)
        med_rest = np.median(rest)
        devs[i] = abs(100.0 * (healthy_values[i] - med_rest) / (abs(med_rest) + 1e-9))
    return devs


def calibrate_pct_change_thresholds(
    healthy_df: pd.DataFrame,
    features: list[str] = None,
    observe_fa_rate: float = 0.10,
    warning_fa_rate: float = 0.025,
    high_priority_fa_rate: float = 0.005,
    enforce_min_samples: bool = True,
) -> dict:
    """
    Returns {feature: {"observe": pct, "warning": pct, "high_priority": pct,
    "n_samples": n, "fa_rates_used": {...}}} calibrated from REAL
    confirmed-healthy data (healthy_df must already be filtered to a
    CONFIRMED_HEALTHY_WINDOW -- this function does not check that for you).

    fa_rate = the fraction of genuinely healthy readings expected to cross
    that threshold by chance. Lower fa_rate = higher threshold = fewer false
    alarms but slower real-fault detection. This tradeoff is a human choice;
    change the *_fa_rate arguments to reflect your actual tolerance.
    """
    features = features or BASELINE_KEY_FEATURES
    result = {}
    for feat in features:
        if feat not in healthy_df.columns:
            continue
        vals = healthy_df[feat].dropna().astype(float).values
        n = len(vals)
        devs = _leave_one_out_abs_pct_deviations(vals)
        if len(devs) == 0:
            continue

        entry = {"n_samples": n, "fa_rates_used": {
            "observe": observe_fa_rate, "warning": warning_fa_rate, "high_priority": high_priority_fa_rate}}

        checks = [("observe", observe_fa_rate, MIN_SAMPLES_FOR_OBSERVE),
                   ("warning", warning_fa_rate, MIN_SAMPLES_FOR_WARNING),
                   ("high_priority", high_priority_fa_rate, MIN_SAMPLES_FOR_HIGH_PRIORITY)]
        for name, fa_rate, min_n in checks:
            if enforce_min_samples and n < min_n:
                entry[name] = None
                entry[f"{name}_status"] = (
                    f"REFUSED: only {n} samples, need >={min_n} for a reliable "
                    f"{100*(1 - fa_rate):.1f}th percentile estimate")
            else:
                entry[name] = float(np.percentile(devs, 100 * (1 - fa_rate)))
                entry[f"{name}_status"] = "CALIBRATED"
        result[feat] = entry
    return result


def calibrate_diagnostic_evidence_thresholds(healthy_df: pd.DataFrame,
                                                fa_rate: float = 0.05) -> dict:
    """
    Calibrates the diagnostic-evidence-engine thresholds (currently
    hardcoded in health_assessment.py::diagnostic_evidence() -- see the
    inconsistency flagged in reports/thumb_rule_sheet.md) the same way:
    single fa_rate per signal (these are evidence triggers, not severity
    tiers, so one rate is enough rather than three).

    Kurtosis/crest are handled differently -- calibrated as
    (healthy_mean + k*healthy_std) rather than a percent-change, since they
    are not baseline-relative quantities.
    """
    out = {}
    for key, cols in DIAGNOSTIC_EVIDENCE_FEATURES.items():
        best = None
        for col in cols:
            if col not in healthy_df.columns:
                continue
            vals = healthy_df[col].dropna().astype(float).values
            devs = _leave_one_out_abs_pct_deviations(vals)
            if len(devs) < MIN_SAMPLES_FOR_OBSERVE:
                out[key] = {"threshold_pct": None, "status": f"REFUSED: only {len(devs)} samples"}
                continue
            thr = float(np.percentile(devs, 100 * (1 - fa_rate)))
            best = thr if best is None else min(best, thr)  # conservative across X/Y
        if best is not None:
            out[key] = {"threshold_pct": best, "status": "CALIBRATED", "fa_rate_used": fa_rate}

    for col, name in [("X_Kurtosis", "kurtosis"), ("X_CrestFactor", "crest_factor")]:
        if col in healthy_df.columns:
            vals = healthy_df[col].dropna().astype(float).values
            if len(vals) >= MIN_SAMPLES_FOR_OBSERVE:
                mean, std = float(np.mean(vals)), float(np.std(vals))
                out[name] = {"threshold": mean + 3 * std, "healthy_mean": mean, "healthy_std": std,
                              "status": "CALIBRATED (mean + 3*std)"}
            else:
                out[name] = {"threshold": None, "status": f"REFUSED: only {len(vals)} samples"}
    return out


def write_calibrated_thresholds_yaml(pct_thresholds: dict, evidence_thresholds: dict,
                                       output_path: str) -> str:
    """Writes a standalone YAML file -- does NOT overwrite project.yaml
    automatically. Review before merging into the real config."""
    payload = {
        "status": "CALIBRATED_FROM_REAL_DATA -- REVIEW BEFORE USE",
        "generated_by": "src/baseline/threshold_calibration.py",
        "baseline_pct_change_thresholds": pct_thresholds,
        "diagnostic_evidence_thresholds": evidence_thresholds,
    }
    with open(output_path, "w") as f:
        yaml.dump(payload, f, sort_keys=False, default_flow_style=False)
    return output_path


if __name__ == "__main__":
    import argparse
    from src.utilities.config import PROJECT_ROOT

    p = argparse.ArgumentParser(description="Calibrate thresholds from confirmed-healthy data")
    p.add_argument("--features-csv", default=os.path.join(PROJECT_ROOT, "data", "features", "session_features.csv"))
    p.add_argument("--asset", default=None, help="Filter to one asset (else uses all GOOD rows in the file)")
    p.add_argument("--out", default=os.path.join(PROJECT_ROOT, "config", "calibrated_thresholds.yaml"))
    args = p.parse_args()

    df = pd.read_csv(args.features_csv, parse_dates=["Timestamp"])
    df = df[df["Data_Quality_Flag"] == "GOOD"]
    if args.asset:
        df = df[df["Plummer_Block_ID"] == args.asset]

    print(f"Calibrating from {len(df)} GOOD sessions "
          f"({'asset=' + args.asset if args.asset else 'ALL assets pooled -- only valid if genuinely comparable'})")

    pct_thr = calibrate_pct_change_thresholds(df)
    ev_thr = calibrate_diagnostic_evidence_thresholds(df)

    for feat, e in pct_thr.items():
        print(f"  {feat}: n={e['n_samples']} observe={e['observe']} warning={e['warning']} high={e['high_priority']}")
    for k, e in ev_thr.items():
        print(f"  [evidence] {k}: {e}")

    out_path = write_calibrated_thresholds_yaml(pct_thr, ev_thr, args.out)
    print(f"\nWrote {out_path} -- REVIEW before merging into config/project.yaml")
