# =============================================================================
# src/health/bearing_failure_stage.py
#
# 4-stage rolling-element bearing failure model, built from features THIS
# pipeline already computes. Conceptual stages follow standard bearing-PHM
# literature (e.g. commonly cited in SKF/ISO 13373-adjacent practice):
#
#   Stage 1 (ultra-high-frequency / ultrasonic)  -- NOT MEASURABLE with the
#            current triaxial accelerometer setup (no ultrasonic/PeakVue
#            channel exists in the real data contract). Always reported
#            UNMEASURABLE for this stage -- never guessed.
#   Stage 2 (discrete defect frequencies)        -- envelope/BPFO/BPFI/BSF
#            amplitude elevated vs this asset's own baseline
#   Stage 3 (sidebands / impacting)              -- crest factor AND
#            envelope kurtosis both elevated (impulsive behaviour)
#   Stage 4 (catastrophic)                       -- RMS rising AND
#            temperature rising AND crest factor DROPPING. This
#            "crest factor drops right before failure" pattern was
#            independently verified against published vibration-analysis
#            literature earlier in this project (see
#            reports/thumb_rule_sheet.md correction log) -- NOT invented
#            here, and it's the reason a naive "high crest factor = bad"
#            rule alone would miss the most dangerous stage.
# =============================================================================
from __future__ import annotations
import numpy as np
import pandas as pd

STAGE_LABELS = ["UNMEASURABLE", "NO_STAGE_INDICATED", "STAGE_2_DEFECT_FREQUENCIES",
                 "STAGE_3_SIDEBANDS_IMPACTING", "STAGE_4_CATASTROPHIC"]


def classify_bearing_stage(row: pd.Series, envelope_pct_threshold: float = 40.0,
                             crest_elevated_threshold: float = 4.0,
                             kurtosis_elevated_threshold: float = 1.0,
                             temp_rise_c_threshold: float = 5.0) -> dict:
    """
    Returns {stage_1, stage_2, stage_3, stage_4, overall_stage, evidence}.
    All thresholds default to values already used elsewhere in this project
    (health_assessment.py's diagnostic_evidence thresholds) so this stays
    consistent rather than introducing a second, conflicting set of numbers.
    Pass calibrated thresholds (from auto_calibration.py) instead of the
    defaults once enough real data exists -- same pattern as
    health_assessment.py.
    """
    def g(key, default=np.nan):
        v = row.get(key, default)
        return default if pd.isna(v) else v

    envelope_pct = g("Envelope_RMS_Max_PctChange_vs_Baseline")
    crest_x = g("X_CrestFactor")
    kurt_env = g("Envelope_Kurtosis_Max")
    rms_pct = g("RMS_Resultant_PctChange_vs_Baseline")
    temp_rise_pct = g("Bearing_Temperature_C_PctChange_vs_Baseline")

    stage_1 = "UNMEASURABLE"  # never guessed -- no ultrasonic channel in the real data contract

    stage_2_active = not np.isnan(envelope_pct) and envelope_pct > envelope_pct_threshold
    stage_3_active = (not np.isnan(crest_x) and crest_x > crest_elevated_threshold) and \
                      (not np.isnan(kurt_env) and kurt_env > kurtosis_elevated_threshold)
    # Stage 4: the counterintuitive signature -- RMS and temperature both
    # rising WHILE crest factor is comparatively LOW (not elevated). A
    # simple ">threshold" rule on crest factor alone would miss this.
    stage_4_active = (not np.isnan(rms_pct) and rms_pct > 60) and \
                      (not np.isnan(temp_rise_pct) and temp_rise_pct > 0) and \
                      (not np.isnan(crest_x) and crest_x < crest_elevated_threshold)

    if stage_4_active:
        overall = "STAGE_4_CATASTROPHIC"
    elif stage_3_active:
        overall = "STAGE_3_SIDEBANDS_IMPACTING"
    elif stage_2_active:
        overall = "STAGE_2_DEFECT_FREQUENCIES"
    else:
        overall = "NO_STAGE_INDICATED"

    evidence = []
    if stage_2_active:
        evidence.append(f"Envelope energy {envelope_pct:+.0f}% vs baseline (>{envelope_pct_threshold:.0f}% trigger)")
    if stage_3_active:
        evidence.append(f"Crest factor {crest_x:.2f} and envelope kurtosis {kurt_env:.2f} both elevated (impacting)")
    if stage_4_active:
        evidence.append(f"RMS {rms_pct:+.0f}% and temperature rising while crest factor ({crest_x:.2f}) is "
                          f"comparatively LOW -- the late-stage 'smoothing out' signature, not a healthy sign")

    return {
        "stage_1_ultrasonic": stage_1,
        "stage_2_defect_frequencies": "ACTIVE" if stage_2_active else "NOT_ACTIVE",
        "stage_3_sidebands_impacting": "ACTIVE" if stage_3_active else "NOT_ACTIVE",
        "stage_4_catastrophic": "ACTIVE" if stage_4_active else "NOT_ACTIVE",
        "overall_stage": overall,
        "evidence": evidence,
    }


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.utilities.config import PROJECT_ROOT
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "features",
                                     "session_features_with_baseline_and_anomaly.csv"), parse_dates=["Timestamp"])
    for asset in sorted(df["Plummer_Block_ID"].unique()):
        latest = df[df["Plummer_Block_ID"] == asset].sort_values("Timestamp").iloc[-1]
        result = classify_bearing_stage(latest)
        print(f"{asset}: {result['overall_stage']}")
        for e in result["evidence"]:
            print(f"   - {e}")
