# =============================================================================
# src/data_generation/signal_physics.py
#
# Physically-interpretable synthetic triaxial vibration signal generator.
#
# Per project philosophy (Section 12 of the master brief): Faker is used only
# for identifiers/timestamps/comments elsewhere in the pipeline, NEVER for
# vibration waveforms. Waveforms here are built from explicit physical
# components: shaft-synchronous harmonics + bearing-impact impulse trains
# (impact -> resonance excitation -> decaying oscillation) + broadband /
# sensor noise, combined through a per-axis mixing matrix so X, Y and Z are
# never identical channels.
#
# x(t) = shaft_synchronous + harmonics + fault_component + broadband_noise
#        + sensor_noise
# =============================================================================
from __future__ import annotations
import numpy as np
from scipy.signal import fftconvolve
from scipy.integrate import cumulative_trapezoid
from dataclasses import dataclass, field
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utilities.config import get_bearing_geometry, shaft_frequency_hz

FAULT_TYPES = [
    "Healthy",
    "Imbalance",
    "Misalignment",
    "Mechanical_Looseness",
    "Outer_Race_Bearing",
    "Inner_Race_Bearing",
    "Rolling_Element_Bearing",
]


@dataclass
class AxisMix:
    """Per-axis relative gains so X/Y/Z respond differently to the same
    physical mechanism. Values are dimensionless relative weights."""
    shaft_gain: dict = field(default_factory=lambda: {"X": 1.00, "Y": 0.82, "Z": 0.42})
    fault_radial_gain: dict = field(default_factory=lambda: {"X": 1.00, "Y": 0.92, "Z": 0.35})
    fault_axial_gain: dict = field(default_factory=lambda: {"X": 0.30, "Y": 0.35, "Z": 1.00})
    noise_std: dict = field(default_factory=lambda: {"X": 0.0045, "Y": 0.0050, "Z": 0.0040})


def _rpm_instantaneous(t: np.ndarray, rpm_mean: float, rng: np.random.Generator,
                        drift_amp: float = 0.55, drift_period_s: float = 40.0,
                        noise_std: float = 0.06) -> np.ndarray:
    """Natural RPM variability: slow sinusoidal drift + small random noise.
    Not perfectly constant -- see Section 13 of the master brief."""
    drift = drift_amp * np.sin(2 * np.pi * t / drift_period_s + rng.uniform(0, 2 * np.pi))
    noise = rng.normal(0, noise_std, size=t.shape)
    return rpm_mean + drift + noise


def _impulse_train(t: np.ndarray, fs: float, impact_freq_hz: float, resonance_freq_hz: float,
                    decay_tau_s: float, amplitude: float, rng: np.random.Generator,
                    jitter_frac: float = 0.02, am_freq_hz: float | None = None,
                    am_depth: float = 0.0) -> np.ndarray:
    """
    Bearing-defect-like component:
        impact train -> resonance excitation -> exponentially decaying
        oscillation -> measured accelerometer response.
    Optional amplitude modulation (am_freq_hz, am_depth) reproduces the
    load-zone passage effect used for inner-race-like defects.
    """
    if impact_freq_hz <= 0 or amplitude <= 0:
        return np.zeros_like(t)

    duration = t[-1] - t[0]
    n_impacts = int(duration * impact_freq_hz) + 3
    base_times = np.arange(n_impacts) / impact_freq_hz
    jitter = rng.normal(0, jitter_frac / max(impact_freq_hz, 1e-6), n_impacts)
    impact_times = base_times + jitter
    impact_times = impact_times[(impact_times >= 0) & (impact_times < duration)]

    idx = (impact_times * fs).astype(int)
    idx = idx[(idx >= 0) & (idx < len(t))]
    amps = np.full(idx.shape, amplitude, dtype=float)
    if am_freq_hz is not None and am_depth > 0:
        amps = amps * (1 + am_depth * np.cos(2 * np.pi * am_freq_hz * impact_times[: len(idx)]))
    # small impact-to-impact amplitude variability (real defects are not identical)
    amps = amps * rng.normal(1.0, 0.08, size=amps.shape).clip(0.5, 1.5)

    delta = np.zeros_like(t)
    delta[idx] = amps

    kernel_duration = min(6.0 * decay_tau_s, duration)
    kernel_n = max(int(kernel_duration * fs), 8)
    tk = np.arange(kernel_n) / fs
    kernel = np.exp(-tk / decay_tau_s) * np.sin(2 * np.pi * resonance_freq_hz * tk)

    response = fftconvolve(delta, kernel, mode="full")[: len(t)]
    return response


def _looseness_component(t: np.ndarray, fs: float, fr_hz: float, amplitude: float,
                          rng: np.random.Generator) -> np.ndarray:
    """Mechanical-looseness-like signature: multiple shaft harmonics plus
    intermittent broadband/impulsive behaviour and half-order content."""
    phase = 2 * np.pi * fr_hz * t
    sig = np.zeros_like(t)
    for n, w in [(1, 0.35), (2, 0.30), (3, 0.22), (4, 0.16), (5, 0.10), (0.5, 0.12), (1.5, 0.10)]:
        sig += amplitude * w * np.sin(n * phase + rng.uniform(0, 2 * np.pi))
    # sporadic broadband impacts (looseness rattling), not tied to bearing geometry
    n_impacts = int((t[-1] - t[0]) * fr_hz * 2.2)
    impact_idx = rng.integers(0, len(t), size=max(n_impacts, 1))
    impulse = np.zeros_like(t)
    impulse[impact_idx] += rng.normal(0, amplitude * 1.4, size=impact_idx.shape)
    tau = 0.01
    kernel_n = int(6 * tau * fs)
    tk = np.arange(kernel_n) / fs
    kernel = np.exp(-tk / tau) * np.sin(2 * np.pi * 60.0 * tk)
    sig += fftconvolve(impulse, kernel, mode="full")[: len(t)]
    return sig


def generate_session_waveform(
    rpm_mean: float,
    duration_s: float,
    fs: float,
    condition: str,
    severity: float,
    rng: np.random.Generator,
    axis_mix: AxisMix | None = None,
    base_scale: float = 1.0,
) -> dict:
    """
    Generate one triaxial (Ax, Ay, Az) synthetic measurement session.

    Parameters
    ----------
    condition : one of FAULT_TYPES
    severity  : 0.0 (no fault contribution) .. 1.0+ (strong fault signature).
                Healthy uses severity as a small stable-operation scale only.
    Returns dict with t, rpm_inst, Ax_g, Ay_g, Az_g, ground_truth (dict of
    the simulated defect frequencies -- KNOWN ONLY BECAUSE THIS IS SYNTHETIC
    DATA; a real deployment would not have this ground truth).
    """
    assert condition in FAULT_TYPES, f"Unknown condition {condition}"
    axis_mix = axis_mix or AxisMix()
    n = int(round(duration_s * fs))
    t = np.arange(n) / fs

    rpm_inst = _rpm_instantaneous(t, rpm_mean, rng)
    fr_inst = rpm_inst / 60.0
    phase = 2 * np.pi * cumulative_trapezoid(fr_inst, t, initial=0.0)
    fr_mean = shaft_frequency_hz(rpm_mean)

    geo = get_bearing_geometry()
    bf = geo.frequencies(rpm_mean)  # ground truth synthetic BPFO/BPFI/BSF/FTF

    axes = {}
    ground_truth = {"condition": condition, "severity": severity, **{f"sim_{k}_hz": v for k, v in bf.items()}}

    for axis in ("X", "Y", "Z"):
        shaft = base_scale * axis_mix.shaft_gain[axis] * (
            0.028 * np.sin(phase + 0.0)
            + 0.010 * np.sin(2 * phase + 0.35)
            + 0.004 * np.sin(3 * phase + 0.9)
        )

        fault_component = np.zeros_like(t)

        if condition == "Healthy":
            pass  # only stable shaft-synchronous content + noise

        elif condition == "Imbalance":
            # dominant radial 1X, weak axial
            fault_component += axis_mix.fault_radial_gain[axis] * severity * 0.06 * np.sin(phase)

        elif condition == "Misalignment":
            # 1X + 2X + elevated axial content
            fault_component += axis_mix.fault_radial_gain[axis] * severity * 0.035 * np.sin(phase)
            fault_component += axis_mix.fault_axial_gain[axis] * severity * 0.045 * np.sin(2 * phase + 0.6)

        elif condition == "Mechanical_Looseness":
            loose = _looseness_component(t, fs, fr_mean, amplitude=severity * 0.030, rng=rng)
            fault_component += axis_mix.fault_radial_gain[axis] * loose

        elif condition == "Outer_Race_Bearing":
            resp = _impulse_train(
                t, fs, impact_freq_hz=bf["BPFO"], resonance_freq_hz=950.0,
                decay_tau_s=0.010, amplitude=severity * 0.045, rng=rng, jitter_frac=0.015,
            )
            fault_component += axis_mix.fault_radial_gain[axis] * resp

        elif condition == "Inner_Race_Bearing":
            resp = _impulse_train(
                t, fs, impact_freq_hz=bf["BPFI"], resonance_freq_hz=1100.0,
                decay_tau_s=0.008, amplitude=severity * 0.045, rng=rng, jitter_frac=0.02,
                am_freq_hz=fr_mean, am_depth=0.5,
            )
            fault_component += axis_mix.fault_radial_gain[axis] * resp

        elif condition == "Rolling_Element_Bearing":
            resp = _impulse_train(
                t, fs, impact_freq_hz=bf["BSF"], resonance_freq_hz=850.0,
                decay_tau_s=0.012, amplitude=severity * 0.040, rng=rng, jitter_frac=0.03,
                am_freq_hz=bf["FTF"], am_depth=0.35,
            )
            fault_component += axis_mix.fault_radial_gain[axis] * resp

        broadband_noise = rng.normal(0, axis_mix.noise_std[axis], size=n)
        # low, incoherent structural-band content present on every channel
        structural = 0.003 * np.sin(2 * np.pi * (2.4 + 0.05 * rng.standard_normal()) * t + rng.uniform(0, 2 * np.pi))

        axes[axis] = shaft + fault_component + broadband_noise + structural

    result = {
        "t": t,
        "rpm_inst": rpm_inst,
        "Ax_g": axes["X"],
        "Ay_g": axes["Y"],
        "Az_g": axes["Z"],
        "ground_truth": ground_truth,
    }
    return result


def inject_quality_fault(waveform: dict, fault_kind: str, rng: np.random.Generator) -> dict:
    """Corrupt an otherwise-good synthetic record to test the quality gate.
    fault_kind in {'clipping','dropout','spike','duplicate_timestamps',
    'unstable_rpm'}"""
    wf = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in waveform.items()}
    n = len(wf["t"])

    if fault_kind == "clipping":
        limit = 0.06
        for ax in ("Ax_g", "Ay_g", "Az_g"):
            wf[ax] = np.clip(wf[ax], -limit, limit)

    elif fault_kind == "dropout":
        start = rng.integers(0, max(n - n // 10, 1))
        span = n // 12
        for ax in ("Ax_g", "Ay_g", "Az_g"):
            wf[ax][start:start + span] = 0.0

    elif fault_kind == "spike":
        n_spikes = 8
        idx = rng.integers(0, n, size=n_spikes)
        for ax in ("Ax_g", "Ay_g", "Az_g"):
            wf[ax][idx] += rng.choice([-1, 1], size=n_spikes) * rng.uniform(0.3, 0.6, size=n_spikes)

    elif fault_kind == "unstable_rpm":
        wf["rpm_inst"] = wf["rpm_inst"] + np.linspace(0, 6.0, n)  # runaway drift

    wf["quality_fault_injected"] = fault_kind
    return wf


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    wf = generate_session_waveform(27.7, 10.0, 4096, "Outer_Race_Bearing", 0.8, rng)
    print("samples:", len(wf["t"]), "Ax range:", wf["Ax_g"].min(), wf["Ax_g"].max())
    print("ground truth:", wf["ground_truth"])
