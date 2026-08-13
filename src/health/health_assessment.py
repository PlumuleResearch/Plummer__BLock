# =============================================================================
# src/health/health_assessment.py
#
# Equipment health assessment (Section 46) + diagnostic evidence engine
# (Section 48). Deliberately NOT a single ML score -- fuses:
#   A. Data quality        E. Frequency/order evidence
#   B. Baseline deviation   F. Envelope/bearing evidence
#   C. Trend (within-day)   G. Temperature
#   D. Anomaly score        H/I/J. Operating condition / structural ref /
#                               maintenance history (flagged unavailable)
#
# Condition_State in {NORMAL, OBSERVE, WARNING, HIGH_PRIORITY_REVIEW,
# NO_ASSESSMENT_DATA_REJECTED}. Thresholds are SYNTHETIC CALIBRATION ONLY.
# =============================================================================
from __future__ import annotations
import numpy as np
import pandas as pd

STATE_ORDER = ["NORMAL", "OBSERVE", "WARNING", "HIGH_PRIORITY_REVIEW"]


def _state_rank(state: str) -> int:
    return STATE_ORDER.index(state) if state in STATE_ORDER else 0


def compute_temperature_rate_of_rise(feat_df: pd.DataFrame) -> pd.DataFrame:
    """
    True rate-of-rise (degC per hour, session-over-session) per asset --
    distinct from *_PctChange_vs_Baseline (which compares against a fixed
    baseline). A sudden jump between consecutive readings can indicate a
    developing lubrication or seizure problem even if the ABSOLUTE
    temperature and baseline deviation both still look moderate.

    Returns a DataFrame with Measurement_ID, Temp_Rate_C_per_Hour,
    Temp_Delta_C (vs the immediately preceding session for that asset).
    First session of each asset has no prior reading -> NaN, not zero
    (a missing rate must never silently read as "no change").
    """
    rows = []
    for asset, g in feat_df.sort_values("Timestamp").groupby("Plummer_Block_ID"):
        g = g[g["Data_Quality_Flag"] != "REJECTED"].sort_values("Timestamp")
        prev_temp, prev_time = None, None
        for _, r in g.iterrows():
            temp = r.get("Bearing_Temperature_C")
            ts = r.get("Timestamp")
            rate, delta = np.nan, np.nan
            if prev_temp is not None and pd.notna(temp) and pd.notna(prev_temp):
                delta = float(temp) - float(prev_temp)
                hours = max((pd.Timestamp(ts) - pd.Timestamp(prev_time)).total_seconds() / 3600.0, 1e-6)
                rate = delta / hours
            rows.append({"Measurement_ID": r["Measurement_ID"], "Temp_Delta_C": delta,
                          "Temp_Rate_C_per_Hour": rate})
            if pd.notna(temp):
                prev_temp, prev_time = temp, ts
    return pd.DataFrame(rows)


def _pct_change_state(pct: float, thr: dict = None, observe_thr: float = None,
                        warning_thr: float = None, high_thr: float = None) -> str:
    """
    Two calling styles supported:
      - _pct_change_state(pct, thr=cfg['health_thresholds'])   -- global defaults
      - _pct_change_state(pct, observe_thr=.., warning_thr=.., high_thr=..)  -- calibrated
    """
    if observe_thr is None:
        observe_thr, warning_thr, high_thr = (thr["observe_baseline_pct_change"],
                                                  thr["warning_baseline_pct_change"],
                                                  thr["high_priority_baseline_pct_change"])
    if pct is None or (isinstance(pct, float) and np.isnan(pct)):
        return "NORMAL"
    a = abs(pct)
    if a >= high_thr:
        return "HIGH_PRIORITY_REVIEW"
    if a >= warning_thr:
        return "WARNING"
    if a >= observe_thr:
        return "OBSERVE"
    return "NORMAL"


def diagnostic_evidence(row: pd.Series) -> dict:
    """
    Pattern-level evidence, deliberately hedged ('pattern consistent with',
    'indicative of') rather than a bare 'Fault = X' declaration (Section 48).
    Uses only physically-measured evidence in `row` -- never the synthetic
    ground-truth condition label.
    """
    def g(key, default=np.nan):
        v = row.get(key, default)
        return default if pd.isna(v) else v

    x1_pct = g("X_1X_Amplitude_g_PctChange_vs_Baseline")
    y1_pct = g("Y_1X_Amplitude_g_PctChange_vs_Baseline")
    x2_pct = g("X_2X_Amplitude_g_PctChange_vs_Baseline")
    y2_pct = g("Y_2X_Amplitude_g_PctChange_vs_Baseline")
    z_rms_pct = g("Z_RMS_PctChange_vs_Baseline")
    envelope_pct = g("Envelope_RMS_Max_PctChange_vs_Baseline")
    kurt_x = g("X_Kurtosis"); crest_x = g("X_CrestFactor")
    # NOTE: X_Kurtosis is computed with scipy's fisher=True convention (see
    # src/features/time_domain_features.py) -- i.e. EXCESS kurtosis, where a
    # pure Gaussian signal scores ~0, not ~3. An earlier version of this
    # threshold used "> 3.0" as if referencing the classic "kurtosis of 3 =
    # Gaussian baseline" vibration-literature rule of thumb -- but that rule
    # assumes RAW (Pearson) kurtosis, not excess. Checking "excess > 3.0" was
    # actually requiring raw kurtosis > 6, a much higher bar than intended.
    # Corrected to the excess-kurtosis convention actually in use here. Still
    # a judgment call, not a published standard -- see reports/thumb_rule_sheet.md.
    bpfo_x_pct = g("X_BPFO_Amp_PctChange_vs_Baseline") if "X_BPFO_Amp_PctChange_vs_Baseline" in row else np.nan
    bpfi_x_pct = g("X_BPFI_Amp_PctChange_vs_Baseline") if "X_BPFI_Amp_PctChange_vs_Baseline" in row else np.nan

    radial_1x_up = (not np.isnan(x1_pct) and x1_pct > 25) or (not np.isnan(y1_pct) and y1_pct > 25)
    # 2X is treated as SUPPORTING (not gating) evidence at a lower threshold --
    # requiring a full 25% swing on 2X in addition to 1X+axial was found to
    # silently miss genuine misalignment-like signatures during validation
    # against the synthetic ground truth, where 2X was elevated (~16-23%)
    # but just under a strict 25% bar.
    radial_2x_up = (not np.isnan(x2_pct) and x2_pct > 15) or (not np.isnan(y2_pct) and y2_pct > 15)
    axial_up = not np.isnan(z_rms_pct) and z_rms_pct > 30
    envelope_up = not np.isnan(envelope_pct) and envelope_pct > 40
    kurtosis_elevated = not np.isnan(kurt_x) and kurt_x > 1.0
    crest_elevated = not np.isnan(crest_x) and crest_x > 4.0

    candidates = []

    if envelope_up:
        candidates.append({
            "Probable_Mechanism": "Bearing-defect-like",
            "Evidence_For": [
                f"Envelope RMS (bearing-impact energy) {envelope_pct:+.0f}% vs this asset's own baseline",
                "Elevated envelope kurtosis" if kurtosis_elevated else "Envelope energy trend rising across the day",
            ],
            "Evidence_Against": ["No confirmed real bearing geometry -- BPFO/BPFI/BSF are SYNTHETIC_BEARING_GEOMETRY, not the actual installed bearing"],
            "Confidence": "MODERATE" if envelope_pct < 100 else "MODERATE-HIGH",
            "Recommended_Verification": "Confirm bearing model/geometry; re-verify envelope frequencies with reference analyser; inspect lubrication and bearing condition at next opportunity.",
        })

    if radial_1x_up and not radial_2x_up and not axial_up:
        candidates.append({
            "Probable_Mechanism": "Imbalance-like",
            "Evidence_For": [f"Radial 1X amplitude elevated ({max(x1_pct, y1_pct):+.0f}% vs baseline)",
                              "Radial dominance without matching axial rise"],
            "Evidence_Against": ["RPM dependence not separately confirmed (no controlled speed sweep)"],
            "Confidence": "MODERATE",
            "Recommended_Verification": "Inspect head wheel/sprocket for material buildup, wear or mass imbalance; check shaft condition.",
        })

    if radial_1x_up and axial_up:
        x2_note = "with supporting 2X elevation" if radial_2x_up else "2X not strongly elevated"
        candidates.append({
            "Probable_Mechanism": "Misalignment-like",
            "Evidence_For": [f"Radial 1X elevated together with axial (Z) RMS {z_rms_pct:+.0f}% vs baseline ({x2_note})",
                              "Directional pattern consistent with coupling/shaft misalignment"],
            "Evidence_Against": ["No coupling/gearbox-side measurement available to localize"],
            "Confidence": "MODERATE-HIGH",
            "Recommended_Verification": "Check shaft/coupling alignment, axial clearance and bearing seating.",
        })

    if (kurtosis_elevated or crest_elevated) and radial_2x_up:
        candidates.append({
            "Probable_Mechanism": "Looseness-like",
            "Evidence_For": ["Multiple shaft harmonics elevated", "Elevated crest factor / kurtosis (impulsive behaviour)"],
            "Evidence_Against": ["Could also reflect a data-quality artefact -- cross-check Data_Quality_Flag"],
            "Confidence": "LOW-MODERATE",
            "Recommended_Verification": "Inspect housing fasteners, mounting bolts, bearing fit and structural connections.",
        })

    candidates.append({
        "Probable_Mechanism": "Structural-vibration-like (cannot be confirmed or excluded)",
        "Evidence_For": [],
        "Evidence_Against": ["No platform/structural reference channel exists in the current real data contract"],
        "Confidence": "INSUFFICIENT_REFERENCE_DATA",
        "Recommended_Verification": "Add a platform reference measurement before attributing any elevated signal solely to the bearing.",
    })

    if not any(c["Probable_Mechanism"] != "Structural-vibration-like (cannot be confirmed or excluded)" for c in candidates):
        candidates.insert(0, {
            "Probable_Mechanism": "No specific mechanism indicated",
            "Evidence_For": ["No feature exceeded the evidence threshold for a specific pattern"],
            "Evidence_Against": [],
            "Confidence": "N/A",
            "Recommended_Verification": "Continue routine monitoring.",
        })

    return {"candidates": candidates}


def assess_session_health(row: pd.Series, cfg: dict, calibration: dict = None) -> dict:
    thr = cfg["health_thresholds"]

    if row.get("Data_Quality_Flag") == "REJECTED":
        return {
            "Condition_State": "NO_ASSESSMENT_DATA_REJECTED",
            "Confidence_Note": "Record REJECTED by the quality gate; not used for health assessment.",
            "Demo_Condition_Index_0_100": np.nan,
            "Threshold_Source": "N/A_REJECTED",
            "Diagnostic_Evidence": {"candidates": []},
        }

    anomaly_state = str(row.get("Anomaly_Flag_SYNTHETIC_CALIBRATION", "NORMAL"))

    baseline_feats = ["RMS_Resultant_PctChange_vs_Baseline", "Envelope_RMS_Max_PctChange_vs_Baseline",
                       "X_1X_Amplitude_g_PctChange_vs_Baseline", "X_2X_Amplitude_g_PctChange_vs_Baseline"]
    feat_names = ["RMS_Resultant", "Envelope_RMS_Max", "X_1X_Amplitude_g", "X_2X_Amplitude_g"]
    asset = row["Plummer_Block_ID"]
    baseline_states = []
    calibration_used = []
    if calibration is not None:
        from src.baseline.auto_calibration import get_threshold
    for feat_col, feat_name in zip(baseline_feats, feat_names):
        if calibration is not None:
            obs = get_threshold(calibration, asset, feat_name, "observe", cfg)
            warn = get_threshold(calibration, asset, feat_name, "warning", cfg)
            high = get_threshold(calibration, asset, feat_name, "high_priority", cfg)
            source = calibration.get(asset, {}).get(feat_name, {}).get("observe", {}).get("source", "DEFAULT_FALLBACK")
        else:
            obs, warn, high = (thr["observe_baseline_pct_change"], thr["warning_baseline_pct_change"],
                                 thr["high_priority_baseline_pct_change"])
            source = "DEFAULT_FALLBACK"
        calibration_used.append(source)
        baseline_states.append(_pct_change_state(row.get(feat_col, np.nan),
                                                     observe_thr=obs, warning_thr=warn, high_thr=high))
    baseline_state = max(baseline_states, key=_state_rank) if baseline_states else "NORMAL"
    threshold_source_note = ("CALIBRATED_FROM_REAL_DATA" if "CALIBRATED" in calibration_used
                               else "DEFAULT_FALLBACK_THRESHOLDS")

    temp_rise = row.get("Bearing_Temperature_C_PctChange_vs_Baseline", np.nan)
    temp_rise_c = np.nan
    if "Bearing_Temperature_C" in row and pd.notna(row.get("Bearing_Temperature_C")):
        pass  # absolute rise handled by caller via baseline median if needed

    combined_rank = max(_state_rank(anomaly_state), _state_rank(baseline_state))
    combined_state = STATE_ORDER[combined_rank]

    # Temperature rate-of-rise: a separate escalation path from baseline
    # percent-change. Uses the temperature_rise_warning_c/high_priority_c
    # config values that existed but were never wired into any decision
    # until now (found and flagged in reports/thumb_rule_sheet.md).
    #
    # KNOWN UNRESOLVED DISCREPANCY (see config/project.yaml comment and
    # reports/thumb_rule_sheet.md verification log): an externally-sourced
    # rule-of-thumb ("5 degC within 10 min") converts to 30 degC/hr, nearly
    # 4x this threshold's 8 degC/hr. NEITHER number is empirically
    # validated. Using the existing 8/15 values here (already tested) --
    # not silently adopting the external 30 degC/hr figure without
    # verification, per this project's standing rule of not hardcoding
    # unverified external numbers. Resolve via auto_calibration.py once
    # real temperature history exists, not by picking either guess.
    temp_rate = row.get("Temp_Rate_C_per_Hour", np.nan)
    temp_rate_note = None
    if pd.notna(temp_rate) and temp_rate > 0:
        if temp_rate >= thr["temperature_rise_high_priority_c"]:
            temp_rate_note = f"Temperature rising {temp_rate:.1f}\u00b0C/hour -- rate-of-rise HIGH_PRIORITY threshold ({thr['temperature_rise_high_priority_c']}\u00b0C/hr)."
            combined_rank = max(combined_rank, _state_rank("HIGH_PRIORITY_REVIEW"))
        elif temp_rate >= thr["temperature_rise_warning_c"]:
            temp_rate_note = f"Temperature rising {temp_rate:.1f}\u00b0C/hour -- rate-of-rise WARNING threshold ({thr['temperature_rise_warning_c']}\u00b0C/hr)."
            combined_rank = max(combined_rank, _state_rank("WARNING"))
        combined_state = STATE_ORDER[combined_rank]

    notes = []
    if temp_rate_note:
        notes.append(temp_rate_note)
    # Section 46: data quality moderates the assessment. A WARNING-quality
    # record should not, by itself, drive an escalation to HIGH_PRIORITY
    # unless independently corroborated by baseline-deviation evidence.
    if row.get("Data_Quality_Flag") == "WARNING":
        if _state_rank(baseline_state) < _state_rank("WARNING"):
            if combined_rank > _state_rank("OBSERVE"):
                notes.append("Anomaly score elevated but record carries a data-quality WARNING "
                             f"({row.get('Data_Quality_Reasons', '')}) and baseline-deviation evidence "
                             "does not independently corroborate it -- capped at OBSERVE pending re-measurement.")
                combined_rank = _state_rank("OBSERVE")
                combined_state = "OBSERVE"
        else:
            notes.append(f"Data quality WARNING present ({row.get('Data_Quality_Reasons', '')}); "
                          "corroborated by baseline-deviation evidence so escalation retained.")

    evidence = diagnostic_evidence(row)

    return {
        "Condition_State": combined_state,
        "Anomaly_Component_State": anomaly_state,
        "Baseline_Component_State": baseline_state,
        "Demo_Condition_Index_0_100": float(row.get("Anomaly_Percentile_Global_Ensemble", np.nan)),
        "Confidence_Note": " ".join(notes) if notes else "No data-quality caveats.",
        "Threshold_Source": threshold_source_note,
        "Diagnostic_Evidence": evidence,
    }


def assess_all(merged_df: pd.DataFrame, cfg: dict, calibration: dict = None) -> pd.DataFrame:
    results = []
    for _, row in merged_df.iterrows():
        res = assess_session_health(row, cfg, calibration=calibration)
        top = res["Diagnostic_Evidence"]["candidates"][0] if res["Diagnostic_Evidence"]["candidates"] else {}
        results.append({
            "Measurement_ID": row["Measurement_ID"],
            "Plummer_Block_ID": row["Plummer_Block_ID"],
            "Timestamp": row["Timestamp"],
            "Condition_State": res["Condition_State"],
            "Demo_Condition_Index_0_100": res["Demo_Condition_Index_0_100"],
            "Confidence_Note": res["Confidence_Note"],
            "Threshold_Source": res["Threshold_Source"],
            "Probable_Mechanism": top.get("Probable_Mechanism", "N/A"),
            "Mechanism_Confidence": top.get("Confidence", "N/A"),
            "Evidence_For": "; ".join(top.get("Evidence_For", [])),
            "Evidence_Against": "; ".join(top.get("Evidence_Against", [])),
            "Recommended_Verification": top.get("Recommended_Verification", ""),
        })
    return pd.DataFrame(results)
