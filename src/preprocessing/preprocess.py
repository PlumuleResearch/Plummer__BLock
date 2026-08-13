# =============================================================================
# src/preprocessing/preprocess.py
#
# Controlled, configurable preprocessing (Section 20). Operates on a COPY of
# the raw waveform -- the archived .npz raw file is never modified. Returns
# processing metadata alongside the processed signal so every downstream
# feature can be traced back to exact filter/window settings used.
# =============================================================================
from __future__ import annotations
import numpy as np
from scipy import signal as sps

PROCESSING_VERSION = "preprocess_v1.0"


def detrend_and_center(x: np.ndarray) -> np.ndarray:
    """Remove linear trend and mean (DC offset from mounting/sensor bias)."""
    return sps.detrend(x, type="linear")


def highpass_filter(x: np.ndarray, fs: float, cutoff_hz: float = 0.05, order: int = 4) -> np.ndarray:
    """
    Gentle high-pass to remove sub-shaft-frequency DC/thermal drift while
    preserving the ~0.46 Hz shaft-synchronous content (cutoff is set well
    below fr so 1X is not attenuated). Zero-phase (filtfilt) for offline
    analysis -- no phase distortion of the diagnostic content.
    """
    sos = sps.butter(order, cutoff_hz, btype="highpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def hann_window(x: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Apply a Hann window and return (windowed_signal, coherent_gain).
    Coherent gain = mean(window) is required to correct FFT amplitude back
    to physical units (Section 21/24).
    """
    win = sps.windows.hann(len(x), sym=False)
    coherent_gain = float(np.mean(win))
    return x * win, coherent_gain


def preprocess_session(waveform: dict, fs: float, highpass_cutoff_hz: float = 0.05) -> dict:
    """
    Full controlled preprocessing chain for one session's Ax/Ay/Az.
    Returns processed (unwindowed, detrended+filtered) signals plus the
    settings used, WITHOUT touching the original waveform dict.
    """
    out = {"processing_version": PROCESSING_VERSION,
           "highpass_cutoff_hz": highpass_cutoff_hz, "fs": fs}
    for axis in ("Ax_g", "Ay_g", "Az_g"):
        x = waveform[axis].astype(np.float64)
        x = detrend_and_center(x)
        x = highpass_filter(x, fs, cutoff_hz=highpass_cutoff_hz)
        out[axis] = x
    out["rpm_inst"] = waveform["rpm_inst"]
    out["t"] = waveform["t"]
    return out


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.data_generation.signal_physics import generate_session_waveform

    rng = np.random.default_rng(3)
    wf = generate_session_waveform(27.6, 20, 4096, "Healthy", 0.0, rng)
    proc = preprocess_session(wf, fs=4096)
    print("Raw mean:", wf["Ax_g"].mean(), "Processed mean:", proc["Ax_g"].mean())
    win, cg = hann_window(proc["Ax_g"])
    print("Coherent gain:", cg)
