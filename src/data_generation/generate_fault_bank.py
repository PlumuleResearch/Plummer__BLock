# =============================================================================
# src/data_generation/generate_fault_bank.py
#
# TRACK B -- SYNTHETIC FAULT BENCHMARK (Section 4/40).
#
# A much larger population of virtual rotating assets with KNOWN synthetic
# fault mechanisms, used ONLY to demonstrate supervised classification. This
# population is NEVER mixed with Track A (the real 3-block pilot) and its
# accuracy must never be presented as IMFA plant performance.
#
# Raw waveforms are generated but NOT persisted to disk (Track B does not
# need a permanent raw archive the way the real pilot does) -- only the
# resulting engineered feature row is kept, which keeps this benchmark
# lightweight while still reusing the exact same feature-engineering code
# path as the real pipeline (no duplicated logic, no drift between tracks).
# =============================================================================
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utilities.config import load_config, PROJECT_ROOT
from src.data_generation.signal_physics import generate_session_waveform, FAULT_TYPES
from src.features.feature_engineering import build_session_feature_row

OUT_DIR = os.path.join(PROJECT_ROOT, "data", "features")
os.makedirs(OUT_DIR, exist_ok=True)

N_VIRTUAL_ASSETS_PER_CLASS = 15
SESSIONS_PER_VIRTUAL_ASSET = 3
RPM_RANGE = (26.0, 29.5)
SEVERITY_RANGE = {
    "Healthy": (0.0, 0.0),
    "Imbalance": (0.25, 1.0),
    "Misalignment": (0.25, 1.0),
    "Mechanical_Looseness": (0.25, 1.0),
    "Outer_Race_Bearing": (0.25, 1.1),
    "Inner_Race_Bearing": (0.25, 1.1),
    "Rolling_Element_Bearing": (0.25, 1.1),
}


def generate_fault_bank() -> pd.DataFrame:
    cfg = load_config()
    fs = cfg["acquisition"]["sampling_rate_hz"]
    duration_s = cfg["acquisition"]["record_duration_s"]
    seed = cfg["project"]["random_seed"] + 777

    rng_master = np.random.default_rng(seed)
    rows = []
    total = len(FAULT_TYPES) * N_VIRTUAL_ASSETS_PER_CLASS * SESSIONS_PER_VIRTUAL_ASSET
    done = 0

    print(f"TRACK B: generating {total} synthetic fault-bank samples "
          f"({len(FAULT_TYPES)} classes x {N_VIRTUAL_ASSETS_PER_CLASS} virtual assets x "
          f"{SESSIONS_PER_VIRTUAL_ASSET} sessions) -- SIMULATION_ONLY, NOT plant data")

    for fault_type in FAULT_TYPES:
        lo, hi = SEVERITY_RANGE[fault_type]
        for asset_idx in range(N_VIRTUAL_ASSETS_PER_CLASS):
            virtual_asset_id = f"VBENCH-{fault_type[:4].upper()}-{asset_idx:03d}"
            asset_rpm = rng_master.uniform(*RPM_RANGE)
            base_severity = rng_master.uniform(lo, hi) if hi > 0 else 0.0
            base_temp = rng_master.uniform(48.0, 58.0)

            for s in range(SESSIONS_PER_VIRTUAL_ASSET):
                session_seed = seed + hash((fault_type, asset_idx, s)) % 1_000_000
                rng = np.random.default_rng(session_seed)
                rpm_session = asset_rpm + rng.normal(0, 0.25)
                severity_session = float(np.clip(base_severity + rng.normal(0, 0.06), 0, 1.3))

                wf = generate_session_waveform(rpm_session, duration_s, fs, fault_type, severity_session, rng)
                measurement_id = f"FBANK-{virtual_asset_id}-S{s}"
                meta = {
                    "Measurement_ID": measurement_id, "Session_ID": virtual_asset_id,
                    "Plummer_Block_ID": virtual_asset_id, "Timestamp": pd.Timestamp("2026-01-01") + pd.Timedelta(hours=s),
                    "Sampling_Frequency_Hz": fs, "Record_Duration_s": duration_s,
                    "RPM_mean": rpm_session, "Bearing_Temperature_C": base_temp + rng.normal(0, 0.5),
                    "Ambient_Temperature_C": None, "Raw_File": "NOT_PERSISTED_TRACK_B",
                }
                row = build_session_feature_row(wf, meta, cfg)
                row["Fault_Type"] = fault_type
                row["Health_Label"] = "Healthy" if fault_type == "Healthy" else "Faulty"
                row["Group_ID"] = virtual_asset_id
                row["Simulated_Severity"] = severity_session
                row["Dataset_Tag"] = "DEMO_SYNTHETIC_TRACK_B"
                rows.append(row)
                done += 1
                if done % 50 == 0 or done == total:
                    print(f"  ... {done}/{total}")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "fault_bank_features.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nWrote {len(df)} rows x {df.shape[1]} cols -> {out_csv}")
    print(df.groupby("Fault_Type").size())
    print("Quality flags:\n", df["Data_Quality_Flag"].value_counts())
    return df


if __name__ == "__main__":
    generate_fault_bank()
