# =============================================================================
# src/signal_processing/envelope_analysis.py
#
# Envelope / Hilbert-transform bearing diagnostic pipeline (Section 27/28):
#   raw acceleration -> band-pass around resonance -> Hilbert transform
#   -> analytic signal -> |.| -> envelope waveform -> remove mean
#   -> FFT of envelope -> envelope spectrum -> match BPFO/BPFI/BSF/FTF
#
# The resonance band is a CONFIGURABLE engineering setting (project.yaml),
# not an ad-hoc choice -- for the synthetic data it matches the known
# simulated resonance carrier used in signal_physics.py, which also serves
# as a validation check (Section 28).
# =============================================================================
from __future__ import annotations
import numpy as np
from scipy.signal import hilbert, butter, sosfiltfilt
from scipy.stats import kurtosis

from src.signal_processing.fft_analysis import one_sided_fft, get_peak_near, band_energy


def bandpass(x: np.ndarray, fs: float, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    nyq = fs / 2.0
    low_hz = max(low_hz, 1e-3)
    high_hz = min(high_hz, nyq * 0.98)
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def envelope_spectrum(x: np.ndarray, fs: float, resonance_band_hz: tuple[float, float]) -> dict:
    """
    Full envelope pipeline. Returns the envelope waveform, its spectrum and
    scalar envelope statistics used as ML features.
    """
    filtered = bandpass(x, fs, *resonance_band_hz)
    analytic = hilbert(filtered)
    envelope = np.abs(analytic)
    envelope_centered = envelope - np.mean(envelope)

    spec = one_sided_fft(envelope_centered, fs=fs)

    stats = {
        "envelope_rms": float(np.sqrt(np.mean(envelope_centered ** 2))),
        "envelope_peak": float(np.max(np.abs(envelope_centered))),
        "envelope_kurtosis": float(kurtosis(envelope_centered, fisher=True)),
        "envelope_crest": float(np.max(np.abs(envelope_centered)) /
                                 (np.sqrt(np.mean(envelope_centered ** 2)) + 1e-12)),
    }
    return {"envelope": envelope_centered, "freq": spec["freq"], "amp": spec["amp"],
            "delta_f": spec["delta_f"], "resonance_band_hz": resonance_band_hz, **stats}


def bearing_defect_features(env_spec: dict, bearing_freqs: dict, rpm_std: float,
                             max_harmonics: int = 3) -> dict:
    """
    Extract amplitude near BPFO/BPFI/BSF/FTF and their low harmonics from the
    envelope spectrum, with a tolerance that widens with RPM uncertainty and
    accounts for envelope-spectrum resolution.
    """
    freq, amp, delta_f = env_spec["freq"], env_spec["amp"], env_spec["delta_f"]
    out = {}
    total_env_energy = float(np.sum(amp ** 2)) + 1e-30

    for name in ("FTF", "BPFO", "BPFI", "BSF"):
        f0 = bearing_freqs[name]
        for h in range(1, max_harmonics + 1):
            target = f0 * h
            tol = max(2 * delta_f, h * (rpm_std / 60.0) * 3, 0.02)
            amp_h = get_peak_near(freq, amp, target, tol)
            key = f"{name}_x{h}" if h > 1 else name
            out[f"{key}_amp"] = amp_h
            out[f"{key}_hz"] = target
        out[f"{name}_relative_energy"] = (out.get(f"{name}_amp", 0.0) or 0.0) ** 2 / total_env_energy

    out["envelope_band_energy"] = band_energy(freq, amp, 0.05, max(bearing_freqs.values()) * (max_harmonics + 1))
    return out


def validate_defect_recovery(simulated_freq_hz: float, env_spec: dict, tolerance_hz: float = 0.15,
                              detection_multiple: float = 8.0) -> dict:
    """Section 28: automatically checks whether the envelope spectrum
    recovers a simulated bearing defect frequency within tolerance. Used by
    tests/test_signal_processing.py.

    The reference "noise floor" is the MEAN amplitude in a LOCAL window
    around the target frequency (excluding a guard band right around the
    target itself), not the global median across the whole envelope
    spectrum. The envelope spectrum spans a huge dynamic range (up to
    Nyquist) with a heavy-tailed, sparse magnitude distribution -- a global
    median under-estimates the true local noise level enough that, by pure
    chance, an individual noise bin near any arbitrary target frequency can
    exceed 3x the GLOBAL median even with no real defect present. A local
    mean-based reference avoids that false-alarm mode.
    """
    freq, amp = env_spec["freq"], env_spec["amp"]
    guard = 3 * tolerance_hz
    window_lo, window_hi = max(0.05, simulated_freq_hz * 0.4), simulated_freq_hz * 2.5
    local_mask = (freq >= window_lo) & (freq <= window_hi) & \
                 ~((freq >= simulated_freq_hz - guard) & (freq <= simulated_freq_hz + guard))
    local_baseline = float(np.mean(amp[local_mask])) if np.any(local_mask) else float(np.median(amp[freq > 0.05]))
    local_baseline = max(local_baseline, 1e-12)

    target_mask = np.abs(freq - simulated_freq_hz) <= tolerance_hz
    if not np.any(target_mask):
        return {"recovered": False, "peak_amp_near_target": np.nan, "baseline_amp": local_baseline}
    peak = float(np.max(amp[target_mask]))
    return {"recovered": peak > detection_multiple * local_baseline, "peak_amp_near_target": peak,
            "baseline_amp": local_baseline}


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.data_generation.signal_physics import generate_session_waveform
    from src.utilities.config import load_config, get_bearing_geometry

    cfg = load_config()
    rng = np.random.default_rng(7)
    rpm = 27.7
    wf = generate_session_waveform(rpm, 75, 4096, "Outer_Race_Bearing", 0.9, rng)
    geo = get_bearing_geometry(cfg)
    bf = geo.frequencies(rpm)
    print("Simulated BPFO:", bf["BPFO"])

    band = tuple(cfg["envelope_resonance_band_hz"])
    env = envelope_spectrum(wf["Ax_g"], fs=4096, resonance_band_hz=band)
    print("Envelope RMS:", env["envelope_rms"], "Kurtosis:", env["envelope_kurtosis"])

    feats = bearing_defect_features(env, bf, rpm_std=0.3)
    print("BPFO amp:", feats["BPFO_amp"], "BPFO x2 amp:", feats["BPFO_x2_amp"])

    check = validate_defect_recovery(bf["BPFO"], env)
    print("Defect recovery check:", check)
