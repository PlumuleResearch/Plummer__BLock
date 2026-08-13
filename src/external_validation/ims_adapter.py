# =============================================================================
# src/external_validation/ims_adapter.py
#
# Parses the NASA/IMS bearing dataset's raw ASCII format (whitespace-
# delimited, no header, one column per accelerometer channel,
# IMS_SAMPLES_PER_FILE rows per file, one file per ~10-minute snapshot,
# filenames sorted by timestamp = run-to-failure order) and runs it through
# THIS project's existing FFT/envelope pipeline -- reused, not re-derived --
# against the CONFIRMED real bearing geometry in ims_bearing_geometry.py.
#
# Output is tagged Dataset_Tag='EXTERNAL_BENCHMARK_NASA_IMS' and must never
# be merged with Track A (Cuttack pilot) or Track B (synthetic fault bank)
# tables.
# =============================================================================
from __future__ import annotations
import os
import sys
import glob
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.signal_processing.fft_analysis import one_sided_fft, dominant_frequency, spectral_descriptors
from src.signal_processing.envelope_analysis import envelope_spectrum, bearing_defect_features
from src.features.time_domain_features import time_domain_features
from src.external_validation.ims_bearing_geometry import (
    IMS_BEARING_GEOMETRY, IMS_RUN_RPM, IMS_SAMPLING_RATE_HZ, IMS_SAMPLES_PER_FILE,
)


def read_ims_file(path: str) -> np.ndarray:
    """
    One raw IMS file -> ndarray of shape (n_samples, n_channels).
    Whitespace-delimited ASCII, no header -- exactly the documented format.
    """
    arr = np.loadtxt(path)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def extract_snapshot_features(channel_data: np.ndarray, fs: float = IMS_SAMPLING_RATE_HZ,
                                resonance_band_hz: tuple[float, float] = (1500.0, 6000.0)) -> dict:
    """
    Run THIS project's existing FFT + envelope pipeline (unmodified) on one
    channel's 1-second snapshot. resonance_band_hz defaults to a wide
    mid/high band appropriate for a 20 kHz-sampled steel bearing housing --
    unlike the Cuttack config this is NOT tuned/validated against a real
    impact test; treat any envelope result as illustrative, same caveat we
    apply to the Cuttack resonance band.
    """
    feats = time_domain_features(channel_data, "Ch")
    spec = one_sided_fft(channel_data, fs=fs)
    dom = dominant_frequency(spec["freq"], spec["amp"], f_min=1.0)
    desc = spectral_descriptors(spec["freq"], spec["amp"])
    feats.update({f"Dominant_Frequency_Hz": dom["dominant_frequency_hz"],
                   f"Dominant_Amplitude_g": dom["dominant_amplitude_g"],
                   **{f"Spectral_{k}": v for k, v in desc.items()}})

    env = envelope_spectrum(channel_data, fs=fs, resonance_band_hz=resonance_band_hz)
    bf = IMS_BEARING_GEOMETRY.frequencies(IMS_RUN_RPM)
    bdef = bearing_defect_features(env, bf, rpm_std=0.0, max_harmonics=2)
    feats.update({"Envelope_RMS": env["envelope_rms"], "Envelope_Kurtosis": env["envelope_kurtosis"],
                   "BPFO_Amp": bdef.get("BPFO_amp"), "BPFI_Amp": bdef.get("BPFI_amp"),
                   "BSF_Amp": bdef.get("BSF_amp"), "FTF_Amp": bdef.get("FTF_amp")})
    return feats


def build_run_to_failure_table(folder: str, channel_index: int = 0,
                                 file_glob: str = "*") -> pd.DataFrame:
    """
    Loops every raw IMS file in `folder` (sorted by filename, which IS
    chronological order in the real dataset -- files are timestamp-named),
    extracts one feature row per file for the chosen channel, and returns a
    run-to-failure feature table -- exactly the shape Track C / prognostics
    work would need, which was NOT built for the Cuttack pilot.
    """
    files = sorted(glob.glob(os.path.join(folder, file_glob)))
    rows = []
    for i, f in enumerate(files):
        data = read_ims_file(f)
        if channel_index >= data.shape[1]:
            raise ValueError(f"channel_index {channel_index} out of range for {f} with {data.shape[1]} channels")
        channel = data[:, channel_index]
        row = extract_snapshot_features(channel)
        row["File"] = os.path.basename(f)
        row["Snapshot_Index"] = i
        row["Dataset_Tag"] = "EXTERNAL_BENCHMARK_NASA_IMS"
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", help="Path to a folder of raw IMS files (e.g. .../2nd_test)")
    parser.add_argument("--channel", type=int, default=0)
    args = parser.parse_args()
    df = build_run_to_failure_table(args.folder, channel_index=args.channel)
    print(df[["File", "Ch_RMS", "Ch_Kurtosis", "Envelope_RMS", "BPFO_Amp", "BPFI_Amp"]].to_string())
