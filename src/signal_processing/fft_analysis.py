# =============================================================================
# src/signal_processing/fft_analysis.py
#
# FFT / frequency-domain + shaft-order analysis (Sections 21, 24, 25, 26).
#
# Because only the AVERAGE RPM is available in the real data contract (no
# tachometer/encoder), extracted 1X/2X/3X amplitudes are explicitly labelled
# STEADY_SPEED_ORDER_FEATURES, never TRUE_ORDER_TRACKING.
# =============================================================================
from __future__ import annotations
import numpy as np
from scipy.signal import find_peaks, welch


def one_sided_fft(x: np.ndarray, fs: float, window: str = "hann") -> dict:
    """
    Correctly-scaled one-sided amplitude spectrum.
      delta_f = fs / N     (frequency resolution)
      fN      = fs / 2     (Nyquist)
    Amplitude is corrected for: (1) one-sided doubling, (2) Hann coherent
    gain, so the reported amplitude is the true single-sided physical
    amplitude in g, not an arbitrary FFT bin magnitude.
    """
    n = len(x)
    if window == "hann":
        win = np.hanning(n)
        coherent_gain = float(np.mean(win))
    else:
        win = np.ones(n)
        coherent_gain = 1.0

    xw = x * win
    spectrum = np.fft.rfft(xw)
    freq = np.fft.rfftfreq(n, d=1.0 / fs)

    amp = np.abs(spectrum) / n            # raw two-sided-equivalent scaling
    amp = amp / coherent_gain             # correct for window attenuation
    amp[1:-1] *= 2.0                      # one-sided doubling (skip DC and Nyquist bin)

    delta_f = fs / n
    return {"freq": freq, "amp": amp, "delta_f": delta_f, "nyquist_hz": fs / 2.0,
            "coherent_gain": coherent_gain, "n": n}


def welch_psd(x: np.ndarray, fs: float, nperseg: int | None = None) -> dict:
    """Supplemental stable spectral estimator. Does NOT replace the FFT."""
    nperseg = nperseg or min(len(x), 8192)
    f, pxx = welch(x, fs=fs, nperseg=nperseg, window="hann")
    return {"freq": f, "psd": pxx}


def dominant_frequency(freq: np.ndarray, amp: np.ndarray, f_min: float = 0.05) -> dict:
    mask = freq >= f_min
    if not np.any(mask):
        return {"dominant_frequency_hz": np.nan, "dominant_amplitude_g": np.nan}
    idx = np.argmax(amp[mask])
    return {"dominant_frequency_hz": float(freq[mask][idx]),
            "dominant_amplitude_g": float(amp[mask][idx])}


def spectral_descriptors(freq: np.ndarray, amp: np.ndarray) -> dict:
    p = amp ** 2
    total = np.sum(p) + 1e-30
    centroid = float(np.sum(freq * amp) / (np.sum(amp) + 1e-30))
    prob = p / total
    prob_nonzero = prob[prob > 0]
    entropy = float(-np.sum(prob_nonzero * np.log2(prob_nonzero)))
    peaks, _ = find_peaks(amp, prominence=np.max(amp) * 0.05 if np.max(amp) > 0 else 0)
    return {"spectral_centroid_hz": centroid, "spectral_entropy": entropy,
            "spectral_energy": float(total), "significant_peak_count": int(len(peaks))}


def band_energy(freq: np.ndarray, amp: np.ndarray, low: float, high: float) -> float:
    mask = (freq >= low) & (freq < high)
    return float(np.sum(amp[mask] ** 2))


def get_peak_near(freq: np.ndarray, amp: np.ndarray, target_hz: float, tolerance_hz: float) -> float:
    mask = np.abs(freq - target_hz) <= tolerance_hz
    if not np.any(mask):
        return np.nan
    return float(np.max(amp[mask]))


def order_tolerance_hz(delta_f: float, rpm_std: float, order_n: int) -> float:
    """
    Matching tolerance for order n accounts for: FFT bin resolution AND
    RPM uncertainty (an order-n line shifts by n * (rpm_std/60)).
    """
    rpm_uncertainty_hz = order_n * (rpm_std / 60.0)
    return max(2 * delta_f, rpm_uncertainty_hz, 0.02)


def extract_shaft_orders(freq: np.ndarray, amp: np.ndarray, rpm_mean: float, rpm_std: float,
                          delta_f: float, max_order: int = 5) -> dict:
    """
    STEADY_SPEED_ORDER_FEATURES: amplitude near n*fr using average RPM only.
    This is explicitly NOT true angular-domain order tracking (no
    tachometer/encoder available in the real data contract).
    """
    fr = rpm_mean / 60.0
    result = {"order_basis": "STEADY_SPEED_ORDER_FEATURES", "fr_hz": fr}
    for n in range(1, max_order + 1):
        target = n * fr
        tol = order_tolerance_hz(delta_f, rpm_std, n)
        result[f"{n}X_hz_target"] = target
        result[f"{n}X_amplitude_g"] = get_peak_near(freq, amp, target, tol)
        result[f"{n}X_tolerance_hz"] = tol
    a1 = result.get("1X_amplitude_g", np.nan)
    result["ratio_2X_1X"] = (result.get("2X_amplitude_g", np.nan) / a1) if a1 and not np.isnan(a1) and a1 > 0 else np.nan
    result["ratio_3X_1X"] = (result.get("3X_amplitude_g", np.nan) / a1) if a1 and not np.isnan(a1) and a1 > 0 else np.nan
    return result


# ---------------------------------------------------------------------------
# DFT/FFT engineering validation (Section 21) -- a verification component,
# not a production feature. Confirms the FFT implementation and demonstrates
# spectral leakage with/without the Hann window.
# ---------------------------------------------------------------------------
def manual_dft(x: np.ndarray) -> np.ndarray:
    n = len(x)
    k = np.arange(n).reshape(-1, 1)
    nn = np.arange(n).reshape(1, -1)
    W = np.exp(-2j * np.pi * k * nn / n)
    return W @ x


def validate_fft_against_manual_dft(n: int = 256, freq_hz: float = 10.0, fs: float = 256.0) -> dict:
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * freq_hz * t)
    manual = manual_dft(x)
    npfft = np.fft.fft(x)
    max_abs_diff = float(np.max(np.abs(manual - npfft)))
    ok = max_abs_diff < 1e-6 * n
    return {"max_abs_diff": max_abs_diff, "tolerance": 1e-6 * n, "pass": bool(ok)}


def demonstrate_spectral_leakage(fs: float = 256.0, n: int = 256, f_on_bin: float = 8.0,
                                  f_off_bin: float = 8.37) -> dict:
    """f_on_bin lands exactly on an FFT bin (k = f*n/fs integer); f_off_bin
    falls between bins to show leakage, and how the Hann window reduces
    side-lobe leakage at the cost of main-lobe widening."""
    t = np.arange(n) / fs

    def spec(freq, windowed):
        x = np.sin(2 * np.pi * freq * t)
        if windowed:
            w = np.hanning(n)
            x = x * w
        return np.abs(np.fft.rfft(x))

    return {
        "freq_axis": np.fft.rfftfreq(n, d=1.0 / fs),
        "on_bin_rect": spec(f_on_bin, False),
        "on_bin_hann": spec(f_on_bin, True),
        "off_bin_rect": spec(f_off_bin, False),
        "off_bin_hann": spec(f_off_bin, True),
        "f_on_bin": f_on_bin, "f_off_bin": f_off_bin,
    }


if __name__ == "__main__":
    v = validate_fft_against_manual_dft()
    print("Manual DFT vs numpy FFT:", v)

    t = np.arange(4096 * 10) / 4096.0
    x = 0.05 * np.sin(2 * np.pi * 0.461 * t) + 0.01 * np.random.default_rng(0).normal(size=len(t))
    spec = one_sided_fft(x, fs=4096.0)
    dom = dominant_frequency(spec["freq"], spec["amp"])
    print("Dominant:", dom, "delta_f:", spec["delta_f"])
    orders = extract_shaft_orders(spec["freq"], spec["amp"], rpm_mean=27.66, rpm_std=0.3, delta_f=spec["delta_f"])
    print("1X amplitude:", orders["1X_amplitude_g"], "target:", orders["1X_hz_target"])
