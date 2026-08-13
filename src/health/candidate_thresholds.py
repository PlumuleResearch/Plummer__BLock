# =============================================================================
# src/health/candidate_thresholds.py
#
# NOT APPLIED ANYWHERE IN THE PIPELINE. This is a reference log of
# externally-sourced threshold claims that were checked against available
# evidence (web search, this project's own empirical results) and their
# verification status -- kept in one place so:
#   (a) confirmed patterns don't get re-derived from scratch later
#   (b) rejected/unverified numbers don't quietly get re-added by someone
#       who didn't see the original reasoning
#   (c) candidates worth testing once real data exists aren't lost
#
# Source: an externally-generated (non-Claude) predictive-maintenance
# rule set pasted into this project's chat, cross-checked against web
# search and this project's own NASA-IMS calibration test results.
# =============================================================================
from __future__ import annotations

CANDIDATE_THRESHOLDS = [
    {
        "claim": "Crest factor rises during developing bearing fault, then DROPS "
                  "in the final catastrophic stage (not monotonic).",
        "status": "CONFIRMED",
        "confidence": "HIGH -- peer-reviewed source (NCBI/PMC, MEMS accelerometer "
                        "bearing-diagnostics study) states this pattern directly, "
                        "independently corroborated by a second industry source found "
                        "earlier in this project. Cross-checked twice via web search.",
        "applied_in": "src/health/bearing_failure_stage.py (Stage 4 logic)",
    },
    {
        "claim": "Layered diagnosis: broadband/structural (ISO-style) as one track, "
                  "bearing-specific high-frequency/envelope as a separate track.",
        "status": "CONFIRMED",
        "confidence": "HIGH -- multiple independent sources state ISO 20816's "
                        "10-1000 Hz broadband RMS does not capture early-stage "
                        "high-frequency bearing-impact energy, which is exactly why "
                        "this project already keeps envelope analysis as a separate "
                        "branch (Section 3, branching architecture) rather than folding "
                        "it into one score.",
        "applied_in": "Overall pipeline architecture (predates this specific check)",
    },
    {
        "claim": "Peak-to-peak acceleration 1.0-1.5g is a normal/healthy range; "
                  "3.0-5.0g indicates harsh impact faults.",
        "status": "REJECTED -- NOT APPLICABLE TO THIS MACHINE",
        "confidence": "The ~1-1.5g figure is real (found a citation for '~1.2g rms' as "
                        "a typical machine reading) but for machinery in the "
                        "hundreds-to-thousands RPM range. Vibration energy scales with "
                        "rotational speed; this project's shaft runs 50-100x slower "
                        "than that reference class. This project's own synthetic "
                        "HEALTHY signal sits at ~0.02-0.05g -- applying 1.0-1.5g as "
                        "'normal' here would flag genuinely healthy readings as "
                        "suspiciously LOW, which isn't even a coherent failure mode.",
        "applied_in": "NOWHERE -- deliberately not implemented",
    },
    {
        "claim": "Alert when BPFO/BPFI/BSF amplitude increases 2.5-3x (+8 to +10dB) "
                  "over its own historical baseline.",
        "status": "UNVERIFIED",
        "confidence": "dB math is internally consistent (20*log10(2.5)=8.0dB checks "
                        "out), but no independent source confirming this SPECIFIC "
                        "ratio as a real threshold was found. This project's own NASA "
                        "IMS contamination test (reports/ -- external validation "
                        "section) found BPFO_Amp behaves less predictably under "
                        "calibration than RMS/envelope features -- reason for real "
                        "skepticism before trusting this number.",
        "applied_in": "NOWHERE YET -- candidate for testing once real bearing-frequency "
                        "history exists and can be checked empirically via "
                        "src/baseline/threshold_calibration.py",
    },
    {
        "claim": "Temperature rate-of-rise alert at 5 degC within a 10-minute window "
                  "(= 30 degC/hour).",
        "status": "UNRESOLVED CONFLICT with this project's own existing (also "
                    "unverified) value",
        "confidence": "This project's config/project.yaml already had "
                        "temperature_rise_warning_c=8 (degC/hour) before this claim was "
                        "checked -- itself an unverified guess. 30 degC/hr vs 8 degC/hr "
                        "is a ~4x disagreement between two unvalidated numbers. Neither "
                        "adopted as correct; existing 8/15 degC/hr values kept as the "
                        "working default since they are already wired in and tested, "
                        "not because they are known to be more correct.",
        "applied_in": "config/project.yaml temperature_rise_warning_c/high_priority_c "
                        "(pre-existing values kept, discrepancy flagged in both the "
                        "config comment and src/health/health_assessment.py)",
    },
    {
        "claim": "ISO 20816-3 zone thresholds (e.g. 1.4/2.8/4.5 mm/s for Group 2 rigid) "
                  "apply directly to this plummer block.",
        "status": "REJECTED -- NOT APPLICABLE, per the standard's own stated scope",
        "confidence": "HIGH -- ISO 20816-3:2022 explicitly states its scope as "
                        "120-30,000 rpm. This shaft runs at ~27.7 rpm, explicitly "
                        "excluded by the standard's own text, not an inference. See "
                        "src/health/iso_reference.py for the applicability checker.",
        "applied_in": "src/health/iso_reference.py -- returns NOT_APPLICABLE for this "
                        "measurement point; kept as reusable reference for a future "
                        "in-scope measurement point (e.g. the motor shaft)",
    },
]


def print_summary():
    for c in CANDIDATE_THRESHOLDS:
        print(f"[{c['status']}] {c['claim']}")
        print(f"    -> {c['applied_in']}")
        print()


if __name__ == "__main__":
    print_summary()
