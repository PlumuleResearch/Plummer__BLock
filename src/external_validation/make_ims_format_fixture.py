# =============================================================================
# src/external_validation/make_ims_format_fixture.py
#
# IMPORTANT: this does NOT create NASA data. It creates a small set of files
# in the EXACT SAME FORMAT as the real IMS dataset (ASCII, whitespace-
# delimited, IMS_SAMPLES_PER_FILE rows, 4 channels, 20 kHz, 2000 rpm,
# real Rexnord ZA-2115 geometry) purely so ims_adapter.py's parser and
# feature-extraction path can be proven correct before the real ~1.5 GB
# dataset is available in this environment. A degrading outer-race defect
# is ramped across the synthetic "run" so the resulting trend plot has
# something meaningful to show -- exactly what the real Set-2 Channel-1
# trend is documented to look like, without claiming to BE that data.
# =============================================================================
from __future__ import annotations
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data_generation.signal_physics import generate_session_waveform
from src.external_validation.ims_bearing_geometry import IMS_RUN_RPM, IMS_SAMPLING_RATE_HZ, IMS_SAMPLES_PER_FILE

FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "external_benchmark", "ims_format_fixture")


def make_fixture(n_files: int = 12, n_channels: int = 4, seed: int = 2004):
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    rng = np.random.default_rng(seed)
    duration_s = IMS_SAMPLES_PER_FILE / IMS_SAMPLING_RATE_HZ  # 1.024 s, matches real file length

    paths = []
    for i in range(n_files):
        severity = 0.0 if i < n_files // 3 else np.interp(i, [n_files // 3, n_files - 1], [0.1, 1.0])
        cols = []
        for ch in range(n_channels):
            condition = "Outer_Race_Bearing" if ch == 0 else "Healthy"
            wf = generate_session_waveform(IMS_RUN_RPM, duration_s, IMS_SAMPLING_RATE_HZ,
                                             condition, severity if ch == 0 else 0.0, rng)
            cols.append(wf["Ax_g"][:IMS_SAMPLES_PER_FILE])
        arr = np.column_stack(cols)
        fname = f"synthetic.{2004}.{1:02d}.{1:02d}.{i:04d}.00"  # timestamp-like, sorts correctly
        path = os.path.join(FIXTURE_DIR, fname)
        np.savetxt(path, arr, fmt="%.6f", delimiter="\t")
        paths.append(path)

    print(f"Wrote {len(paths)} IMS-format fixture files -> {FIXTURE_DIR}")
    print(f"Shape per file: {arr.shape} (matches real: ({IMS_SAMPLES_PER_FILE}, 4))")
    print("Channel 0 has a ramping synthetic outer-race severity 0.0 -> 1.0 across the sequence; "
          "channels 1-3 stay healthy -- THIS IS NOT REAL NASA DATA, format-only fixture.")
    return paths


if __name__ == "__main__":
    make_fixture()
