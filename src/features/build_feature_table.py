# =============================================================================
# src/features/build_feature_table.py
#
# Batch-processes every raw session in data/raw/synthetic_pilot/ (per the
# metadata table produced by generate_pilot_day.py) into the
# SESSION_FEATURE_TABLE (Section 34). One row per Measurement_ID.
# Processes one measurement at a time -- never loads every waveform into
# memory simultaneously (Section 16).
# =============================================================================
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utilities.config import load_config, PROJECT_ROOT
from src.features.feature_engineering import build_session_feature_row

META_PATH = os.path.join(PROJECT_ROOT, "data", "metadata", "pilot_day_metadata.csv")
FEATURE_DIR = os.path.join(PROJECT_ROOT, "data", "features")
os.makedirs(FEATURE_DIR, exist_ok=True)


def load_raw_session(raw_file_rel: str) -> dict:
    path = os.path.join(PROJECT_ROOT, raw_file_rel)
    npz = np.load(path)
    return {k: npz[k] for k in npz.files}


def build_all_features(meta_path: str = META_PATH) -> pd.DataFrame:
    cfg = load_config()
    meta_df = pd.read_csv(meta_path, parse_dates=["Timestamp"])
    rows = []
    for _, meta in meta_df.iterrows():
        meta_dict = meta.to_dict()
        waveform = load_raw_session(meta_dict["Raw_File"])
        row = build_session_feature_row(waveform, meta_dict, cfg)
        rows.append(row)
        print(f"  processed {row['Measurement_ID']:45s} quality={row['Data_Quality_Flag']:9s} "
              f"asset={row['Plummer_Block_ID']}")

    feat_df = pd.DataFrame(rows)
    out_csv = os.path.join(FEATURE_DIR, "session_features.csv")
    out_parquet = os.path.join(FEATURE_DIR, "session_features.parquet")
    feat_df.to_csv(out_csv, index=False)
    try:
        feat_df.to_parquet(out_parquet, index=False)
    except Exception as e:
        print(f"  (parquet write skipped: {e})")

    print(f"\nWrote {len(feat_df)} feature rows x {feat_df.shape[1]} columns -> {out_csv}")
    print(feat_df.groupby(["Plummer_Block_ID", "Data_Quality_Flag"]).size())
    return feat_df


if __name__ == "__main__":
    build_all_features()
