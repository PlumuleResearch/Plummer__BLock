#!/usr/bin/env python3
# =============================================================================
# run_pipeline.py
#
# SINGLE ENTRY POINT. Runs the complete PLUMULE VIBINSIGHT(TM) pipeline
# end-to-end:
#   generate/load data -> quality -> preprocessing -> FFT/order/envelope
#   -> features -> baseline -> anomaly (Track A) -> supervised (Track B)
#   -> health assessment -> maintenance -> database -> figures -> reports
#
# This is the SAME script that will run once real plant data replace the
# synthetic pilot -- only the data source changes (see
# data/real_plant/README_REAL_DATA_SCHEMA.md).
#
# Usage:
#   python run_pipeline.py                  # full run, regenerate everything
#   python run_pipeline.py --skip-data-gen  # reuse existing raw/*.npz + fault bank
# =============================================================================
from __future__ import annotations
import os
import sys
import argparse
import uuid
import json
from datetime import datetime
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from src.utilities.config import load_config, PROJECT_ROOT
from src.data_generation.generate_pilot_day import generate_pilot_day
from src.data_generation.generate_fault_bank import generate_fault_bank
from src.features.build_feature_table import build_all_features, META_PATH
from src.baseline.baseline_engineering import compute_asset_baselines, add_baseline_deviation_columns
import src.baseline.auto_calibration as auto_cal
from src.ml.anomaly_detection import run_anomaly_detection
from src.ml.fault_classification import run_fault_classification
from src.health.health_assessment import assess_all, compute_temperature_rate_of_rise
from src.maintenance.maintenance_engine import build_maintenance_table
from src.db import database as db
from src.reporting import generate_figures as figs
from src.reporting import report_generator as rpt

FEATURE_DIR = os.path.join(PROJECT_ROOT, "data", "features")
FAULT_BANK_PATH = os.path.join(FEATURE_DIR, "fault_bank_features.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-data-gen", action="store_true",
                         help="Reuse existing raw pilot .npz files and fault bank instead of regenerating")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()

    run_id = str(uuid.uuid4())[:8]
    t0 = datetime.now()
    print("=" * 78)
    print(f"PLUMULE VIBINSIGHT(TM) -- run_pipeline.py -- Run_ID={run_id} -- {t0}")
    print("=" * 78)

    cfg = load_config()

    # ---- 1. DATA GENERATION (Track A pilot + Track B fault bank) -----------
    if not args.skip_data_gen or not os.path.exists(META_PATH):
        print("\n[1/9] Generating ONE_DAY_DEMO synthetic pilot data (Track A)...")
        generate_pilot_day()
    else:
        print("\n[1/9] Skipping pilot data generation (--skip-data-gen, existing metadata found).")

    if not args.skip_data_gen or not os.path.exists(FAULT_BANK_PATH):
        print("\n[1b/9] Generating TRACK B synthetic fault bank (this takes ~3 minutes)...")
        generate_fault_bank()
    else:
        print("\n[1b/9] Skipping fault bank generation (--skip-data-gen, existing file found).")

    # ---- 2. FEATURE ENGINEERING (Track A) -----------------------------------
    print("\n[2/9] Building SESSION_FEATURE_TABLE from raw pilot sessions...")
    feat_df = build_all_features()
    meta_df = pd.read_csv(META_PATH, parse_dates=["Timestamp"])

    # ---- 3. BASELINE ENGINEERING --------------------------------------------
    print("\n[3/9] Computing per-asset baselines (EARLY_DAY_PROXY_BASELINE)...")
    baselines = compute_asset_baselines(feat_df)
    feat_df_b = add_baseline_deviation_columns(feat_df, baselines)

    # ---- 4. ANOMALY DETECTION (Track A, reference = Track B healthy) -------
    print("\n[4/9] Running anomaly detection ensemble...")
    fault_bank_df = pd.read_csv(FAULT_BANK_PATH)
    anomaly_df, anomaly_feature_cols = run_anomaly_detection(feat_df_b, fault_bank_df, cfg)

    merged = feat_df_b.merge(
        anomaly_df[["Measurement_ID", "Anomaly_Score_IsolationForest", "Anomaly_Score_PCA_ReconError",
                     "Anomaly_Percentile_IsolationForest", "Anomaly_Percentile_PCA",
                     "Anomaly_Percentile_Global_Ensemble", "RobustZ_MaxAbs_LocalBaseline",
                     "Anomaly_Flag_SYNTHETIC_CALIBRATION"]],
        on="Measurement_ID", how="left",
    )

    # ---- 5. SUPERVISED CLASSIFICATION (Track B, SIMULATION_ONLY benchmark) -
    print("\n[5/9] Running TRACK B supervised fault classification benchmark...")
    classification_out = run_fault_classification(fault_bank_df)

    # ---- 6. HEALTH ASSESSMENT -----------------------------------------------
    print("\n[6/9] Auto-calibrating thresholds from accumulated GOOD-quality data...")
    # Runs every time, no manual invocation. Uses whatever real history has
    # accumulated so far; falls back to config defaults per (asset, feature,
    # tier) until enough samples exist -- see src/baseline/auto_calibration.py
    #
    # Safety chain (see reports/ -- NASA IMS contamination test):
    #   1. Exclude sessions the system's OWN current thresholds already
    #      flagged WARNING/HIGH_PRIORITY_REVIEW from the reference pool.
    #   2. Compare the freshly-calibrated result against the last ACCEPTED
    #      calibration; if any threshold jumped more than 2x, hold the old
    #      value and mark PENDING_REVIEW instead of silently applying it.
    conn_prev = db.get_connection(PROJECT_ROOT)
    db.init_schema(conn_prev)
    previous_calibration = auto_cal.load_previous_calibration_from_db(conn_prev)
    try:
        prev_health = pd.read_sql(
            "SELECT Measurement_ID, Condition_State FROM health_assessment", conn_prev)
        previously_flagged_ids = set(
            prev_health[prev_health["Condition_State"].isin(["WARNING", "HIGH_PRIORITY_REVIEW"])]["Measurement_ID"])
    except Exception:
        previously_flagged_ids = set()
    conn_prev.close()

    raw_calibration = auto_cal.auto_calibrate_thresholds(
        merged, cfg, previously_flagged_ids=previously_flagged_ids)
    calibration = auto_cal.apply_drift_guard(raw_calibration, previous_calibration, max_change_factor=2.0)
    calib_summary = auto_cal.summarize_calibration_state(calibration)

    n_calibrated = (calib_summary["Source"] == "CALIBRATED").sum()
    n_pending = (calib_summary["Source"] == "PENDING_REVIEW").sum()
    n_total = len(calib_summary)
    print(f"  {n_calibrated}/{n_total} combinations CALIBRATED, {n_pending} held at PENDING_REVIEW "
          f"(threshold would have moved >2x -- kept previous trusted value), "
          f"{n_total - n_calibrated - n_pending} still DEFAULT_FALLBACK.")
    if n_pending:
        print(f"  ACTION NEEDED: {n_pending} threshold(s) flagged for human review -- see the "
              f"dashboard's Calibration tab before trusting the new values.")

    temp_rate_df = compute_temperature_rate_of_rise(merged)
    merged = merged.merge(temp_rate_df, on="Measurement_ID", how="left")

    print("\n  Running equipment health assessment + diagnostic evidence engine...")
    health_df = assess_all(merged, cfg, calibration=calibration)

    # ---- 7. MAINTENANCE RECOMMENDATIONS -------------------------------------
    print("\n[7/9] Generating maintenance recommendations...")
    maint_df = build_maintenance_table(health_df)

    # ---- 8. DATABASE ---------------------------------------------------------
    print("\n[8/9] Writing SQLite database (data/database/vibinsight.db)...")
    conn = db.get_connection(PROJECT_ROOT)
    db.init_schema(conn)
    db.write_measurements(conn, meta_df.merge(feat_df[["Measurement_ID", "Data_Quality_Flag"]],
                                                 on="Measurement_ID", how="left"))
    db.write_features_session(conn, merged)
    db.write_baselines(conn, baselines)
    db.write_anomaly_scores(conn, anomaly_df)
    db.write_health_assessment(conn, health_df)
    db.write_maintenance(conn, maint_df)
    db.write_threshold_calibration(conn, run_id, calib_summary)
    db.write_model_registry_entry(conn, {
        "Model_ID": f"track_b_{classification_out['best_model'].lower()}_{run_id}",
        "Model_Type": classification_out["best_model"], "Version": "v1.0",
        "Training_Dataset": "DEMO_SYNTHETIC_TRACK_B_fault_bank", "Feature_Set": json.dumps(classification_out["feature_columns"][:10]) + "...",
        "Training_Date": str(datetime.now().date()), "Metrics": classification_out["model_comparison"],
        "Synthetic_or_Real": "SYNTHETIC", "Notes": "SIMULATION_ONLY benchmark, not IMFA plant performance.",
    })
    db.write_processing_log(conn, run_id, str(t0), json.dumps({"run_profile": cfg["project"]["run_profile"]}),
                              cfg["project"]["random_seed"], "Full pipeline run via run_pipeline.py")
    conn.close()

    # ---- 9. FIGURES + REPORTS -------------------------------------------------
    print("\n[9/9] Generating figures and reports...")
    if not args.skip_figures:
        figs.generate_all_figures(merged, meta_df, anomaly_df, health_df, cfg, classification_out)
    rpt.write_data_dictionary()
    rpt.write_research_basis()
    rpt.write_executive_summary(health_df, maint_df, meta_df)
    rpt.write_asset_condition_reports(merged, health_df, maint_df, anomaly_df, baselines, meta_df)
    rpt.write_final_engineering_report(merged, health_df, maint_df, anomaly_df, baselines, meta_df,
                                         classification_out, cfg)

    merged.to_csv(os.path.join(FEATURE_DIR, "session_features_with_baseline_and_anomaly.csv"), index=False)
    health_df.to_csv(os.path.join(FEATURE_DIR, "health_assessment.csv"), index=False)
    maint_df.to_csv(os.path.join(FEATURE_DIR, "maintenance_recommendations.csv"), index=False)

    elapsed = (datetime.now() - t0).total_seconds()
    print("\n" + "=" * 78)
    print(f"PIPELINE COMPLETE -- Run_ID={run_id} -- elapsed {elapsed:.1f}s")
    print("=" * 78)
    print("\nLatest condition per asset:")
    latest = health_df.sort_values("Timestamp").groupby("Plummer_Block_ID").tail(1)
    print(latest[["Plummer_Block_ID", "Condition_State", "Probable_Mechanism", "Demo_Condition_Index_0_100"]]
          .to_string(index=False))
    print(f"\nTrack B best model: {classification_out['best_model']} "
          f"(balanced accuracy {classification_out['model_comparison'][classification_out['best_model']]['balanced_accuracy']:.3f})")
    return {
        "run_id": run_id, "feat_df": merged, "meta_df": meta_df, "baselines": baselines,
        "anomaly_df": anomaly_df, "health_df": health_df, "maint_df": maint_df,
        "classification_out": classification_out,
    }


if __name__ == "__main__":
    main()
