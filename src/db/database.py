# =============================================================================
# src/db/database.py
#
# Local SQLite database (Section 53). Raw waveforms stay as external .npz
# files; only paths/IDs and derived tables live here.
# =============================================================================
from __future__ import annotations
import os
import sqlite3
import json
import pandas as pd

DB_RELATIVE_PATH = os.path.join("data", "database", "vibinsight.db")


def get_connection(project_root: str) -> sqlite3.Connection:
    path = os.path.join(project_root, DB_RELATIVE_PATH)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return sqlite3.connect(path)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS measurements (
    Measurement_ID TEXT PRIMARY KEY,
    Session_ID TEXT, Plummer_Block_ID TEXT, Timestamp TEXT,
    Sensor_ID TEXT, Sampling_Frequency_Hz REAL, Record_Duration_s REAL,
    Number_of_Samples INTEGER, RPM_mean REAL, RPM_std REAL,
    Bearing_Temperature_C REAL, Raw_File TEXT, Data_Quality_Flag TEXT,
    Data_Quality_Reasons TEXT, Insufficient_Revolutions_Flag INTEGER,
    Processing_Status TEXT DEFAULT 'RAW_INGESTED'
);
CREATE TABLE IF NOT EXISTS features_session (
    Measurement_ID TEXT PRIMARY KEY,
    Plummer_Block_ID TEXT, Timestamp TEXT, feature_json TEXT
);
CREATE TABLE IF NOT EXISTS baseline_stats (
    Plummer_Block_ID TEXT, Feature TEXT, Median REAL, MAD REAL,
    P10 REAL, P90 REAL, N_Sessions INTEGER, Status TEXT,
    PRIMARY KEY (Plummer_Block_ID, Feature)
);
CREATE TABLE IF NOT EXISTS anomaly_scores (
    Measurement_ID TEXT PRIMARY KEY, Plummer_Block_ID TEXT,
    Anomaly_Score_IsolationForest REAL, Anomaly_Score_PCA_ReconError REAL,
    Anomaly_Percentile_IsolationForest REAL, Anomaly_Percentile_PCA REAL,
    Anomaly_Percentile_Global_Ensemble REAL, RobustZ_MaxAbs_LocalBaseline REAL,
    Anomaly_Flag TEXT
);
CREATE TABLE IF NOT EXISTS health_assessment (
    Measurement_ID TEXT PRIMARY KEY, Plummer_Block_ID TEXT, Timestamp TEXT,
    Condition_State TEXT, Demo_Condition_Index_0_100 REAL, Confidence_Note TEXT,
    Probable_Mechanism TEXT, Mechanism_Confidence TEXT,
    Evidence_For TEXT, Evidence_Against TEXT, Recommended_Verification TEXT
);
CREATE TABLE IF NOT EXISTS maintenance_recommendations (
    Measurement_ID TEXT PRIMARY KEY, Plummer_Block_ID TEXT, Timestamp TEXT,
    Condition_State TEXT, Probable_Mechanism TEXT,
    Recommended_Actions TEXT, Reason TEXT
);
CREATE TABLE IF NOT EXISTS maintenance_feedback (
    Inspection_ID TEXT PRIMARY KEY, Asset_ID TEXT, Measurement_ID TEXT,
    Inspection_Date TEXT, Analyst_Hypothesis TEXT, Physical_Finding TEXT,
    Verified_Fault_Type TEXT, Lubrication_Finding TEXT, Alignment_Finding TEXT,
    Fastener_Finding TEXT, Bearing_Condition TEXT, Action_Taken TEXT,
    Bearing_Replaced INTEGER, Parts_Replaced TEXT, Downtime_Hours REAL,
    Post_Maintenance_Result TEXT, Comments TEXT, Logged_At TEXT
);
CREATE TABLE IF NOT EXISTS model_registry (
    Model_ID TEXT PRIMARY KEY, Model_Type TEXT, Version TEXT,
    Training_Dataset TEXT, Feature_Set TEXT, Training_Date TEXT,
    Metrics_JSON TEXT, Synthetic_or_Real TEXT, Notes TEXT
);
CREATE TABLE IF NOT EXISTS processing_log (
    Run_ID TEXT PRIMARY KEY, Timestamp TEXT, Config_Snapshot TEXT,
    Random_Seed INTEGER, Notes TEXT
);
CREATE TABLE IF NOT EXISTS threshold_calibration (
    Run_ID TEXT, Plummer_Block_ID TEXT, Feature TEXT, Tier TEXT,
    Threshold_Pct REAL, Source TEXT, N_Samples INTEGER, Calibrated_At TEXT,
    PRIMARY KEY (Run_ID, Plummer_Block_ID, Feature, Tier)
);
"""


def init_schema(conn: sqlite3.Connection):
    conn.executescript(SCHEMA_SQL)
    # Migration for DBs created before Processing_Status existed
    cols = [r[1] for r in conn.execute("PRAGMA table_info(measurements)").fetchall()]
    if "Processing_Status" not in cols:
        conn.execute("ALTER TABLE measurements ADD COLUMN Processing_Status TEXT DEFAULT 'PROCESSED'")
    conn.commit()


def write_measurements(conn, meta_df: pd.DataFrame):
    """
    Upserts (INSERT OR REPLACE) row-by-row instead of dropping/recreating
    the whole table. The old if_exists='replace' behavior would silently
    wipe out any rows written by the incremental ingestion system
    (src/ingestion/ingest.py) every time the batch demo pipeline ran --
    the two data-entry paths must be able to coexist safely.
    """
    df = meta_df.copy()
    if "Timestamp" in df.columns:
        df["Timestamp"] = df["Timestamp"].astype(str)
    if "Insufficient_Revolutions_Flag" in df.columns:
        df["Insufficient_Revolutions_Flag"] = df["Insufficient_Revolutions_Flag"].astype(int)
    if "Processing_Status" not in df.columns:
        df["Processing_Status"] = "PROCESSED"  # batch pipeline writes fully-processed rows
    cols = ["Measurement_ID", "Session_ID", "Plummer_Block_ID", "Timestamp", "Sensor_ID",
            "Sampling_Frequency_Hz", "Record_Duration_s", "Number_of_Samples", "RPM_mean",
            "RPM_std", "Bearing_Temperature_C", "Raw_File", "Data_Quality_Flag",
            "Quality_Fault_Injected", "Insufficient_Revolutions_Flag", "Processing_Status"]
    present = [c for c in cols if c in df.columns]
    df = df[present].rename(columns={"Quality_Fault_Injected": "Data_Quality_Reasons"})

    placeholders = ",".join(["?"] * len(df.columns))
    col_list = ",".join(df.columns)
    conn.executemany(
        f"INSERT OR REPLACE INTO measurements ({col_list}) VALUES ({placeholders})",
        df.itertuples(index=False, name=None),
    )
    conn.commit()


def _upsert(conn, table: str, df: pd.DataFrame, pk_cols: list[str] = None):
    """Row-level INSERT OR REPLACE. Used instead of to_sql(if_exists='replace')
    everywhere a table might receive rows from BOTH the batch demo pipeline
    AND the incremental ingestion system (src/ingestion/) -- table-level
    replace would silently wipe whichever path wrote last."""
    if len(df) == 0:
        return
    placeholders = ",".join(["?"] * len(df.columns))
    col_list = ",".join(df.columns)
    conn.executemany(
        f"INSERT OR REPLACE INTO {table} ({col_list}) VALUES ({placeholders})",
        df.itertuples(index=False, name=None),
    )
    conn.commit()


def write_features_session(conn, feat_df: pd.DataFrame):
    rows = []
    for _, r in feat_df.iterrows():
        rows.append({
            "Measurement_ID": r["Measurement_ID"], "Plummer_Block_ID": r["Plummer_Block_ID"],
            "Timestamp": str(r["Timestamp"]),
            "feature_json": json.dumps({k: (None if pd.isna(v) else (float(v) if isinstance(v, (int, float)) else str(v)))
                                         for k, v in r.items()}),
        })
    _upsert(conn, "features_session", pd.DataFrame(rows))


def write_baselines(conn, baselines: dict):
    # Intentionally still a full replace: baseline_stats represents the
    # CURRENT single snapshot per asset (recomputed from the full
    # accumulated history every time), not a growing history table.
    rows = []
    for asset, b in baselines.items():
        for feat, s in b["features"].items():
            rows.append({"Plummer_Block_ID": asset, "Feature": feat, "Median": s["median"],
                         "MAD": s["mad"], "P10": s["p10"], "P90": s["p90"],
                         "N_Sessions": s["n"], "Status": b["status"]})
    pd.DataFrame(rows).to_sql("baseline_stats", conn, if_exists="replace", index=False)


def write_anomaly_scores(conn, anomaly_df: pd.DataFrame):
    df = anomaly_df.rename(columns={"Anomaly_Flag_SYNTHETIC_CALIBRATION": "Anomaly_Flag"}).copy()
    keep = ["Measurement_ID", "Plummer_Block_ID", "Anomaly_Score_IsolationForest",
            "Anomaly_Score_PCA_ReconError", "Anomaly_Percentile_IsolationForest",
            "Anomaly_Percentile_PCA", "Anomaly_Percentile_Global_Ensemble",
            "RobustZ_MaxAbs_LocalBaseline", "Anomaly_Flag"]
    _upsert(conn, "anomaly_scores", df[[c for c in keep if c in df.columns]])


def write_health_assessment(conn, health_df: pd.DataFrame):
    df = health_df.copy()
    df["Timestamp"] = df["Timestamp"].astype(str)
    _upsert(conn, "health_assessment", df)


def write_maintenance(conn, maint_df: pd.DataFrame):
    df = maint_df.copy()
    df["Timestamp"] = df["Timestamp"].astype(str)
    _upsert(conn, "maintenance_recommendations", df)


def write_model_registry_entry(conn, entry: dict):
    conn.execute(
        "INSERT OR REPLACE INTO model_registry "
        "(Model_ID, Model_Type, Version, Training_Dataset, Feature_Set, Training_Date, "
        "Metrics_JSON, Synthetic_or_Real, Notes) VALUES (?,?,?,?,?,?,?,?,?)",
        (entry["Model_ID"], entry["Model_Type"], entry["Version"], entry["Training_Dataset"],
         entry["Feature_Set"], entry["Training_Date"], json.dumps(entry["Metrics"]),
         entry["Synthetic_or_Real"], entry.get("Notes", "")),
    )
    conn.commit()


def write_processing_log(conn, run_id: str, timestamp: str, config_snapshot: str, seed: int, notes: str):
    conn.execute(
        "INSERT OR REPLACE INTO processing_log (Run_ID, Timestamp, Config_Snapshot, Random_Seed, Notes) "
        "VALUES (?,?,?,?,?)", (run_id, timestamp, config_snapshot, seed, notes),
    )
    conn.commit()


def write_threshold_calibration(conn, run_id: str, calib_summary_df: pd.DataFrame):
    """Persists the auto-calibration state for this run (Section: automatic
    threshold calibration). One row per (asset, feature, tier) -- auditable
    history of when each combination flipped from DEFAULT_FALLBACK to
    CALIBRATED as real data accumulated."""
    df = calib_summary_df.copy()
    df.insert(0, "Run_ID", run_id)
    df.to_sql("threshold_calibration", conn, if_exists="append", index=False)


def log_maintenance_feedback(conn, feedback: dict):
    """Used by the dashboard's annotation form (Section 50)."""
    cols = ["Inspection_ID", "Asset_ID", "Measurement_ID", "Inspection_Date", "Analyst_Hypothesis",
            "Physical_Finding", "Verified_Fault_Type", "Lubrication_Finding", "Alignment_Finding",
            "Fastener_Finding", "Bearing_Condition", "Action_Taken", "Bearing_Replaced",
            "Parts_Replaced", "Downtime_Hours", "Post_Maintenance_Result", "Comments", "Logged_At"]
    values = [feedback.get(c) for c in cols]
    placeholders = ",".join(["?"] * len(cols))
    conn.execute(f"INSERT OR REPLACE INTO maintenance_feedback ({','.join(cols)}) VALUES ({placeholders})", values)
    conn.commit()
