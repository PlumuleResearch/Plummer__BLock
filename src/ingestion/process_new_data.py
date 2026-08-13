# =============================================================================
# src/ingestion/process_new_data.py
#
# THE "detection/analysis happens from the database" HALF of the system.
# Run this any time after new data has been ingested (src/ingestion/ingest.py)
# -- on a schedule, after a batch of sensor readings arrives, or manually.
#
# Queries the database for measurements with Processing_Status='RAW_INGESTED',
# runs the SAME quality/feature/baseline/calibration/anomaly/health pipeline
# already built and validated for the batch demo, but:
#   - baseline and calibration are computed from the FULL accumulated
#     history already in the database, not a static CSV
#   - only the NEW measurements get quality-gated, feature-engineered and
#     health-assessed (existing processed rows are untouched)
#   - the drift guard still applies (see src/baseline/auto_calibration.py)
#
# This is the function a real deployment would call on a timer (e.g. every
# time new sensor data lands) instead of run_pipeline.py's full-batch mode.
# =============================================================================
from __future__ import annotations
import os
import sys
import json
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utilities.config import PROJECT_ROOT, load_config
from src.db import database as db
from src.features.build_feature_table import load_raw_session
from src.features.feature_engineering import build_session_feature_row
from src.baseline.baseline_engineering import compute_asset_baselines, add_baseline_deviation_columns
import src.baseline.auto_calibration as auto_cal
from src.ml.anomaly_detection import run_anomaly_detection
from src.health.health_assessment import assess_all, compute_temperature_rate_of_rise
from src.maintenance.maintenance_engine import build_maintenance_table

FAULT_BANK_PATH = os.path.join(PROJECT_ROOT, "data", "features", "fault_bank_features.csv")


def _load_accumulated_features(conn) -> pd.DataFrame:
    """Every feature row already processed and stored in the DB -- this IS
    the 'database as source of truth' piece: baseline/calibration are built
    from what's actually in features_session, not from re-reading files."""
    raw = pd.read_sql("SELECT feature_json FROM features_session", conn)
    if len(raw) == 0:
        return pd.DataFrame()
    rows = [json.loads(j) for j in raw["feature_json"]]
    df = pd.DataFrame(rows)
    # format="mixed" because timestamps can arrive from different writers
    # with differing precision (batch pipeline writes second-precision,
    # live ingestion previously wrote microsecond-precision). A strict
    # single-format parse silently breaks the whole downstream chain when
    # the two are mixed -- which is exactly what produced NULL anomaly
    # scores for incrementally-ingested records.
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="mixed")
    return df


def process_pending_measurements(project_root: str = PROJECT_ROOT, cfg: dict = None) -> dict:
    cfg = cfg or load_config()
    conn = db.get_connection(project_root)
    db.init_schema(conn)

    pending = pd.read_sql("SELECT * FROM measurements WHERE Processing_Status = 'RAW_INGESTED'", conn)
    if len(pending) == 0:
        print("No pending measurements to process.")
        conn.close()
        return {"n_processed": 0}

    print(f"Found {len(pending)} pending measurement(s) to process.")

    # ---- 1. Feature-engineer ONLY the new records ---------------------------
    new_rows = []
    for _, meta in pending.iterrows():
        waveform = load_raw_session(meta["Raw_File"])
        row = build_session_feature_row(waveform, meta.to_dict(), cfg)
        new_rows.append(row)
    new_feat_df = pd.DataFrame(new_rows)
    new_feat_df["Timestamp"] = pd.to_datetime(new_feat_df["Timestamp"], format="mixed")

    # ---- 2. Combine with FULL accumulated history from the database --------
    existing_feat_df = _load_accumulated_features(conn)
    all_feat_df = (pd.concat([existing_feat_df, new_feat_df], ignore_index=True)
                    if len(existing_feat_df) else new_feat_df)

    # ---- 3. Baseline + auto-calibration from the FULL accumulated dataset --
    baselines = compute_asset_baselines(all_feat_df)
    all_feat_df_b = add_baseline_deviation_columns(all_feat_df, baselines)

    previous_calibration = auto_cal.load_previous_calibration_from_db(conn)
    try:
        prev_health = pd.read_sql("SELECT Measurement_ID, Condition_State FROM health_assessment", conn)
        previously_flagged_ids = set(
            prev_health[prev_health["Condition_State"].isin(["WARNING", "HIGH_PRIORITY_REVIEW"])]["Measurement_ID"])
    except Exception:
        previously_flagged_ids = set()

    raw_calibration = auto_cal.auto_calibrate_thresholds(all_feat_df_b, cfg, previously_flagged_ids=previously_flagged_ids)
    calibration = auto_cal.apply_drift_guard(raw_calibration, previous_calibration, max_change_factor=2.0)
    calib_summary = auto_cal.summarize_calibration_state(calibration)

    # ---- 4. Anomaly detection (Track B reference, unchanged) ---------------
    fault_bank_df = pd.read_csv(FAULT_BANK_PATH)
    anomaly_df, _ = run_anomaly_detection(all_feat_df_b, fault_bank_df, cfg)
    anomaly_cols = ["Anomaly_Score_IsolationForest", "Anomaly_Score_PCA_ReconError",
                     "Anomaly_Percentile_IsolationForest", "Anomaly_Percentile_PCA",
                     "Anomaly_Percentile_Global_Ensemble", "RobustZ_MaxAbs_LocalBaseline",
                     "Anomaly_Flag_SYNTHETIC_CALIBRATION"]
    # Feature rows loaded back from the database ALREADY contain these
    # anomaly columns from their previous processing run. Merging fresh
    # anomaly results on top without dropping the stale ones makes pandas
    # silently rename both sides to _x/_y suffixes -- so
    # 'Anomaly_Percentile_Global_Ensemble' ceases to exist under that name
    # and every downstream consumer (health assessment's condition index)
    # silently reads NaN instead of erroring. Drop the stale copies first.
    all_feat_df_b = all_feat_df_b.drop(columns=[c for c in anomaly_cols if c in all_feat_df_b.columns])
    merged = all_feat_df_b.merge(
        anomaly_df[["Measurement_ID"] + anomaly_cols],
        on="Measurement_ID", how="left",
    )

    # ---- 5. Health assessment + maintenance for EVERYTHING (cheap, all in memory) ---
    # Temperature rate-of-rise must be computed BEFORE assess_all, exactly as
    # run_pipeline.py does -- this step was previously missing here, so
    # incrementally-processed records silently skipped the temperature
    # escalation path that batch-processed records got.
    temp_rate_df = compute_temperature_rate_of_rise(merged)
    merged = merged.drop(columns=[c for c in ("Temp_Delta_C", "Temp_Rate_C_per_Hour") if c in merged.columns])
    merged = merged.merge(temp_rate_df, on="Measurement_ID", how="left")

    health_df = assess_all(merged, cfg, calibration=calibration)
    maint_df = build_maintenance_table(health_df)

    # ---- 6. Write back ONLY the new records' results, mark PROCESSED -------
    new_ids = set(new_feat_df["Measurement_ID"])
    new_merged = merged[merged["Measurement_ID"].isin(new_ids)]
    new_health = health_df[health_df["Measurement_ID"].isin(new_ids)]
    new_maint = maint_df[maint_df["Measurement_ID"].isin(new_ids)]
    new_anomaly = anomaly_df[anomaly_df["Measurement_ID"].isin(new_ids)]

    db.write_features_session(conn, new_merged)
    db.write_baselines(conn, baselines)  # current snapshot, always safe to refresh
    db.write_anomaly_scores(conn, new_anomaly)
    db.write_health_assessment(conn, new_health)
    db.write_maintenance(conn, new_maint)
    db.write_threshold_calibration(conn, f"incremental-{pd.Timestamp.now().strftime('%Y%m%d%H%M%S')}", calib_summary)

    for mid in new_ids:
        row = new_merged[new_merged["Measurement_ID"] == mid].iloc[0]
        conn.execute(
            "UPDATE measurements SET Processing_Status='PROCESSED', Data_Quality_Flag=?, "
            "Data_Quality_Reasons=? WHERE Measurement_ID=?",
            (row.get("Data_Quality_Flag"), row.get("Data_Quality_Reasons"), mid),
        )
    conn.commit()
    conn.close()

    print(f"Processed {len(new_ids)} new measurement(s). "
          f"Latest states:\n{new_health[['Measurement_ID', 'Plummer_Block_ID', 'Condition_State']].to_string(index=False)}")
    return {"n_processed": len(new_ids), "health_df": new_health, "calibration_summary": calib_summary}


if __name__ == "__main__":
    process_pending_measurements()
