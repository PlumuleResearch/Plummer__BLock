# =============================================================================
# src/maintenance/maintenance_engine.py
#
# Deterministic, explainable maintenance recommendations (Section 49) that
# consume Condition_State + diagnostic evidence + data quality. Every
# recommendation states WHY it was produced. Fault-specific actions are
# appended on top of the general Condition_State action set.
# =============================================================================
from __future__ import annotations

GENERAL_ACTIONS = {
    "NORMAL": [
        "Continue planned monitoring at the current interval.",
        "Preserve this session as part of the evolving baseline.",
        "No intervention indicated by vibration evidence at this time.",
    ],
    "OBSERVE": [
        "Repeat measurement under a comparable operating condition to confirm the reading.",
        "Verify sensor mounting and cable condition.",
        "Cross-check operating RPM/load against previous sessions.",
        "Review recent temperature and lubrication history.",
        "Increase measurement frequency if the trend persists over the next sessions.",
    ],
    "WARNING": [
        "Schedule a targeted inspection at the next practical maintenance window.",
        "Re-verify the reading with a calibrated reference vibration analyser.",
        "Inspect the bearing housing and mounting fasteners.",
        "Review lubrication condition and history.",
        "Compare against platform/structural context if a reference measurement becomes available.",
    ],
    "HIGH_PRIORITY_REVIEW": [
        "Escalate to the maintenance/reliability engineer for review.",
        "Re-verify the measurement immediately with a reference-grade analyser before acting.",
        "Evaluate the trend slope and temperature together with the vibration evidence.",
        "Plan a physical inspection at the earliest safe maintenance opportunity.",
        "Do NOT command a shutdown from this synthetic/unvalidated score alone -- confirm with physical inspection first.",
    ],
    "NO_ASSESSMENT_DATA_REJECTED": [
        "Record was REJECTED by the data-quality gate and excluded from health assessment.",
        "Re-measure as soon as practical; investigate the specific quality-gate reason before trusting future readings from this session.",
    ],
}

MECHANISM_ACTIONS = {
    "Imbalance-like": [
        "Inspect head wheel/sprocket for material buildup, wear, or mass imbalance.",
        "Check shaft condition and associated looseness.",
    ],
    "Misalignment-like": [
        "Check shaft/coupling alignment and axial clearance.",
        "Inspect bearing seating for evidence of misalignment-driven wear.",
    ],
    "Looseness-like": [
        "Inspect housing fasteners, mounting bolts and bearing fit.",
        "Inspect base/support structure and structural connections.",
    ],
    "Bearing-defect-like": [
        "Confirm the actual bearing model/geometry (currently SYNTHETIC/UNKNOWN).",
        "Re-verify envelope frequencies against a reference analyser.",
        "Inspect lubrication and bearing condition; prepare replacement planning if physical inspection supports deterioration.",
    ],
    "Structural-vibration-like (cannot be confirmed or excluded)": [
        "Inspect platform/support stiffness before attributing the signal to the bearing itself.",
        "Consider adding a platform reference channel to distinguish local vs. structural vibration.",
    ],
}


def recommend(condition_state: str, probable_mechanism: str, confidence_note: str = "") -> dict:
    actions = list(GENERAL_ACTIONS.get(condition_state, GENERAL_ACTIONS["OBSERVE"]))
    actions += MECHANISM_ACTIONS.get(probable_mechanism, [])

    reason_parts = [f"Condition_State={condition_state}"]
    if probable_mechanism and probable_mechanism not in ("N/A", "No specific mechanism indicated"):
        reason_parts.append(f"probable mechanism: {probable_mechanism}")
    if confidence_note and confidence_note != "No data-quality caveats.":
        reason_parts.append(confidence_note)
    reason = " | ".join(reason_parts)

    return {"Recommended_Actions": actions, "Reason": reason}


def build_maintenance_table(health_df):
    import pandas as pd
    rows = []
    for _, r in health_df.iterrows():
        rec = recommend(r["Condition_State"], r["Probable_Mechanism"], r["Confidence_Note"])
        rows.append({
            "Measurement_ID": r["Measurement_ID"],
            "Plummer_Block_ID": r["Plummer_Block_ID"],
            "Timestamp": r["Timestamp"],
            "Condition_State": r["Condition_State"],
            "Probable_Mechanism": r["Probable_Mechanism"],
            "Recommended_Actions": " | ".join(rec["Recommended_Actions"]),
            "Reason": rec["Reason"],
        })
    return pd.DataFrame(rows)
