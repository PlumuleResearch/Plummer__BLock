# =============================================================================
# src/data_generation/generate_pilot_day.py
#
# TRACK A -- PROJECT-FAITHFUL PILOT (Section 4 / 17 of the master brief)
#
# Generates ONE DAY of synthetic triaxial measurement sessions for PB-01,
# PB-02 and PB-03, matching the REAL DATA CONTRACT confirmed by the user:
# only RPM, Temperature_C and Ax/Ay/Az raw acceleration exist. No platform
# reference, no tachometer, no confirmed bearing geometry.
#
# Faker is used ONLY for Measurement_ID/Operator_ID/comment-style metadata,
# never for the vibration waveform itself (numpy/scipy physics model in
# signal_physics.py handles that).
#
# Output:
#   data/raw/synthetic_pilot/<Measurement_ID>.npz   (raw waveform, float32)
#   data/metadata/pilot_day_metadata.csv             (one row per session)
#   data/metadata/pilot_day_ground_truth.csv         (SIMULATION-ONLY; not
#                                                      used by the analysis
#                                                      pipeline downstream)
# =============================================================================
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
from faker import Faker

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utilities.config import load_config, PROJECT_ROOT, revolutions_in_window
from src.data_generation.signal_physics import generate_session_waveform, inject_quality_fault, AxisMix

RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "synthetic_pilot")
META_DIR = os.path.join(PROJECT_ROOT, "data", "metadata")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(META_DIR, exist_ok=True)

# ----------------------------------------------------------------------------
# SYNTHETIC ASSUMPTION: per-asset scenario for the one-day demonstration.
# PB-01 stays healthy all day. PB-02 shows a developing outer-race bearing
# signature whose severity ramps across the day. PB-03 shows a developing
# misalignment-like signature. This mirrors the six-week pilot storyline in
# the master brief, compressed into a single day purely so the software
# pipeline can be exercised end-to-end today. It is NOT a claim about the
# real condition of PB-01/02/03.
# ----------------------------------------------------------------------------
ASSET_SCENARIOS = {
    "PB-01": dict(condition="Healthy", severity_start=0.0, severity_end=0.0,
                  rpm_mean=27.55, temp_base=51.5, temp_rise_total=1.2),
    "PB-02": dict(condition="Outer_Race_Bearing", severity_start=0.30, severity_end=0.80,
                  rpm_mean=27.95, temp_base=53.2, temp_rise_total=4.5),
    "PB-03": dict(condition="Misalignment", severity_start=0.25, severity_end=0.60,
                  rpm_mean=27.35, temp_base=52.4, temp_rise_total=2.0),
}

# session_index -> (asset, fault_kind) quality faults injected for gate testing
QUALITY_FAULT_INJECTIONS = {
    ("PB-01", 5): "spike",
    ("PB-02", 6): "dropout",
    ("PB-03", 2): "unstable_rpm",
}


def build_session_schedule(cfg: dict) -> pd.DataFrame:
    demo = cfg["one_day_demo"]
    date = demo["date"]
    n_sessions = demo["sessions_per_asset"]
    interval_h = demo["session_interval_hours"]
    start_hour = demo["start_hour"]

    rows = []
    for asset in cfg["machine"]["assets"]:
        for i in range(n_sessions):
            ts = pd.Timestamp(date) + pd.Timedelta(hours=start_hour + i * interval_h)
            rows.append({"Plummer_Block_ID": asset, "Session_Index": i, "Timestamp": ts})
    return pd.DataFrame(rows)


def generate_pilot_day():
    cfg = load_config()
    seed = cfg["project"]["random_seed"]
    fs = cfg["acquisition"]["sampling_rate_hz"]
    duration_s = cfg["acquisition"]["record_duration_s"]
    target_min_rev = cfg["acquisition"]["target_min_revolutions"]

    rng_master = np.random.default_rng(seed)
    fake = Faker("en_IN")
    Faker.seed(seed)

    schedule = build_session_schedule(cfg)
    meta_rows, gt_rows = [], []

    print(f"Generating ONE_DAY_DEMO pilot dataset: fs={fs} Hz, duration={duration_s}s, "
          f"{len(schedule)} sessions total")

    for _, row in schedule.iterrows():
        asset = row["Plummer_Block_ID"]
        i = int(row["Session_Index"])
        ts = row["Timestamp"]
        scen = ASSET_SCENARIOS[asset]
        n_sessions = cfg["one_day_demo"]["sessions_per_asset"]
        frac = i / max(n_sessions - 1, 1)
        severity = scen["severity_start"] + frac * (scen["severity_end"] - scen["severity_start"])

        # session-level RNG derived from master seed -> fully reproducible
        session_seed = seed + hash((asset, i)) % 100000
        rng = np.random.default_rng(session_seed)

        rpm_mean_session = scen["rpm_mean"] + rng.normal(0, 0.15)
        wf = generate_session_waveform(
            rpm_mean=rpm_mean_session, duration_s=duration_s, fs=fs,
            condition=scen["condition"], severity=severity, rng=rng,
        )

        # temperature: base + slow rise across the day + small noise; bearing
        # defect severity contributes extra frictional heating (physically
        # motivated correlation -- Section 13)
        temp = (
            scen["temp_base"]
            + scen["temp_rise_total"] * frac
            + 3.0 * severity if scen["condition"] != "Healthy" else scen["temp_base"] + scen["temp_rise_total"] * frac
        )
        temp += rng.normal(0, 0.15)

        quality_fault = QUALITY_FAULT_INJECTIONS.get((asset, i))
        if quality_fault:
            wf = inject_quality_fault(wf, quality_fault, rng)

        measurement_id = f"MEAS-{asset}-{ts.strftime('%Y%m%d%H%M')}-{fake.bothify(text='??##').upper()}"
        session_id = f"SESS-{asset}-{ts.strftime('%Y%m%d')}"

        npz_path = os.path.join(RAW_DIR, f"{measurement_id}.npz")
        np.savez_compressed(
            npz_path,
            t=wf["t"].astype(np.float32),
            rpm_inst=wf["rpm_inst"].astype(np.float32),
            Ax_g=wf["Ax_g"].astype(np.float32),
            Ay_g=wf["Ay_g"].astype(np.float32),
            Az_g=wf["Az_g"].astype(np.float32),
        )

        rev_in_window = revolutions_in_window(rpm_mean_session, duration_s)
        meta_rows.append({
            "Measurement_ID": measurement_id,
            "Session_ID": session_id,
            "Plummer_Block_ID": asset,
            "Timestamp": ts,
            "Sensor_ID": "IIS3DWB-DEV-01",
            "Sensor_Type": "Triaxial MEMS (development) - see Section 9 sensor caveats",
            "Sampling_Frequency_Hz": fs,
            "Record_Duration_s": duration_s,
            "Number_of_Samples": len(wf["t"]),
            "Measurement_Position": "Top of Housing",
            "Sensor_Orientation": "X=Horizontal, Y=Vertical, Z=Axial",
            "Mounting_Method": "Magnetic base",
            "Operator_ID": fake.bothify(text="OP-###"),
            "RPM_mean": float(np.mean(wf["rpm_inst"])),
            "RPM_std": float(np.std(wf["rpm_inst"])),
            "Bearing_Temperature_C": float(temp),
            "Ambient_Temperature_C": None,  # UNKNOWN / TO BE MEASURED - not in real data contract
            "Revolutions_In_Window": rev_in_window,
            "Insufficient_Revolutions_Flag": bool(rev_in_window < target_min_rev),
            "Raw_File": os.path.relpath(npz_path, PROJECT_ROOT),
            "Processing_Version": "v1.0",
            "Comments": fake.sentence(nb_words=6) if rng.random() < 0.3 else "",
            "Quality_Fault_Injected": quality_fault or "",
        })

        gt_rows.append({"Measurement_ID": measurement_id, **wf["ground_truth"]})

    meta_df = pd.DataFrame(meta_rows).sort_values(["Plummer_Block_ID", "Timestamp"]).reset_index(drop=True)
    gt_df = pd.DataFrame(gt_rows)

    meta_path = os.path.join(META_DIR, "pilot_day_metadata.csv")
    gt_path = os.path.join(META_DIR, "pilot_day_ground_truth.csv")
    meta_df.to_csv(meta_path, index=False)
    gt_df.to_csv(gt_path, index=False)

    print(f"Wrote {len(meta_df)} session metadata rows -> {meta_path}")
    print(f"Wrote SIMULATION-ONLY ground truth -> {gt_path}")
    print(meta_df.groupby("Plummer_Block_ID")[["RPM_mean", "Bearing_Temperature_C"]].agg(["min", "max"]))
    return meta_df, gt_df


if __name__ == "__main__":
    generate_pilot_day()
