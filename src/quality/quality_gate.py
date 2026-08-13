# =============================================================================
# src/quality/quality_gate.py
#
# Formal data-quality gate (Section 19). Runs BEFORE any condition
# assessment. REJECTED records must never enter baseline/training/health
# assessment; WARNING records carry a machine-readable reason list.
# =============================================================================
from __future__ import annotations
import numpy as np

DROPOUT_ZERO_RUN_SAMPLES = 200 # consecutive exact zeros considered a dropout
SPIKE_SIGMA = 8.0
RPM_STD_WARN = 1.0             # rpm
RPM_STD_REJECT = 3.0           # rpm


def _rail_clipping_fraction(x: np.ndarray) -> float:
    """
    Realistic ADC-saturation ("rail") detection: genuine sensor clipping
    shows up as MANY samples pinned at exactly the same extreme value (a
    flat plateau), not merely a large-but-natural single-sample peak. A
    magnitude-only threshold would misclassify legitimately large vibration
    (e.g. a severe misalignment signature) as a sensor fault, so we instead
    look for repeated identical extreme values.
    """
    if len(x) == 0:
        return 0.0
    vmax, vmin = np.max(x), np.min(x)
    at_max = np.isclose(x, vmax, atol=1e-9, rtol=0)
    at_min = np.isclose(x, vmin, atol=1e-9, rtol=0)
    return float((at_max.sum() + at_min.sum()) / len(x))


def _longest_zero_run(x: np.ndarray) -> int:
    is_zero = (x == 0.0).astype(np.int8)
    if is_zero.sum() == 0:
        return 0
    # run-length via diff trick
    d = np.diff(np.concatenate(([0], is_zero, [0])))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return int((ends - starts).max()) if len(starts) else 0


def run_quality_gate(waveform: dict, meta: dict, cfg: dict) -> dict:
    """
    Parameters
    ----------
    waveform : dict with Ax_g, Ay_g, Az_g, rpm_inst, t (numpy arrays)
    meta     : metadata row (dict-like) for this Measurement_ID
    cfg      : project config

    Returns
    -------
    dict with Data_Quality_Flag in {GOOD, WARNING, REJECTED} and
    Data_Quality_Reasons (list[str]).
    """
    reasons = []
    reject = False

    n_expected = int(round(meta["Sampling_Frequency_Hz"] * meta["Record_Duration_s"]))
    n_actual = len(waveform["Ax_g"])
    if abs(n_actual - n_expected) > 0.01 * n_expected:
        reasons.append(f"SAMPLE_COUNT_MISMATCH expected={n_expected} actual={n_actual}")
        reject = True

    for axis in ("Ax_g", "Ay_g", "Az_g"):
        x = waveform[axis]
        if np.isnan(x).any():
            reasons.append(f"MISSING_SAMPLES_{axis}")
            reject = True

        rail_frac = _rail_clipping_fraction(x)
        if rail_frac > 0.01:
            reasons.append(f"CLIPPING_{axis} rail_frac={rail_frac:.3f}")
            reject = True
        elif rail_frac > 0.001:
            reasons.append(f"CLIPPING_{axis}_MARGINAL rail_frac={rail_frac:.4f}")

        zero_run = _longest_zero_run(x)
        if zero_run >= DROPOUT_ZERO_RUN_SAMPLES:
            reasons.append(f"DROPOUT_{axis} zero_run_samples={zero_run}")
            reject = True

        z = (x - np.median(x)) / (1.4826 * (np.median(np.abs(x - np.median(x))) + 1e-12))
        n_spikes = int(np.sum(np.abs(z) > SPIKE_SIGMA))
        if n_spikes > 20:
            reasons.append(f"EXCESSIVE_SPIKES_{axis} count={n_spikes}")
            reject = True
        elif n_spikes > 0:
            reasons.append(f"SPIKES_{axis}_MARGINAL count={n_spikes}")

    rpm_inst = waveform["rpm_inst"]
    rpm_std = float(np.std(rpm_inst))
    if rpm_std > RPM_STD_REJECT:
        reasons.append(f"UNSTABLE_RPM std={rpm_std:.2f}rpm")
        reject = True
    elif rpm_std > RPM_STD_WARN:
        reasons.append(f"RPM_VARIABILITY_ELEVATED std={rpm_std:.2f}rpm")

    if meta.get("Insufficient_Revolutions_Flag", False):
        reasons.append("INSUFFICIENT_REVOLUTIONS_FOR_LOW_SPEED_1X_DIAGNOSTICS")
        # informational at this acquisition duration -- not rejected outright,
        # but 1X/2X confidence must be downgraded downstream.

    if reject:
        flag = "REJECTED"
    elif reasons:
        flag = "WARNING"
    else:
        flag = "GOOD"
        reasons.append("NO_ISSUES_DETECTED")

    return {"Data_Quality_Flag": flag, "Data_Quality_Reasons": reasons}


if __name__ == "__main__":
    # self-test with a clean synthetic signal
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.data_generation.signal_physics import generate_session_waveform, inject_quality_fault
    from src.utilities.config import load_config

    cfg = load_config()
    rng = np.random.default_rng(5)
    wf = generate_session_waveform(27.6, 75, 4096, "Healthy", 0.0, rng)
    meta = {"Sampling_Frequency_Hz": 4096, "Record_Duration_s": 75, "Insufficient_Revolutions_Flag": False}
    print("Clean:", run_quality_gate(wf, meta, cfg))

    wf_bad = inject_quality_fault(wf, "dropout", rng)
    print("Dropout:", run_quality_gate(wf_bad, meta, cfg))

    wf_energetic = generate_session_waveform(27.6, 75, 4096, "Outer_Race_Bearing", 1.2, rng)
    wf_clip = inject_quality_fault(wf_energetic, "clipping", rng)
    print("Clipping:", run_quality_gate(wf_clip, meta, cfg))

    wf_spike = inject_quality_fault(wf, "spike", rng)
    print("Spike:", run_quality_gate(wf_spike, meta, cfg))
