# =============================================================================
# src/ingestion/ingest.py
#
# THE ENTRY POINT for new sensor data. This is what a real sensor
# integration (MQTT subscriber, serial-port reader, REST endpoint, or a
# scheduled job reading a folder of new CSV files) would call every time a
# new measurement arrives.
#
# Deliberately does ONLY two things: save the raw waveform, insert a
# 'RAW_INGESTED' row into the database. NO analysis happens here. This
# separation matters -- ingestion must never be slowed down or blocked by
# analysis, and a burst of incoming sensor data should never get lost
# because the analysis step was busy. Analysis is a separate, independently
# runnable step: src/ingestion/process_new_data.py.
# =============================================================================
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utilities.config import PROJECT_ROOT
from src.db import database as db

RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "real_plant")
os.makedirs(RAW_DIR, exist_ok=True)


def ingest_raw_measurement(waveform: dict, meta: dict, project_root: str = PROJECT_ROOT) -> str:
    """
    waveform: dict with t, rpm_inst, Ax_g, Ay_g, Az_g (numpy arrays) --
    exactly the same shape the rest of the pipeline already expects, so no
    downstream code needs to change regardless of where this data actually
    came from.

    meta: dict with at minimum Measurement_ID, Plummer_Block_ID, Timestamp,
    Sampling_Frequency_Hz, Record_Duration_s. Additional fields (Sensor_ID,
    Bearing_Temperature_C, RPM_mean, RPM_std) are used if present.

    Returns the Measurement_ID that was ingested.
    """
    measurement_id = meta["Measurement_ID"]
    npz_path = os.path.join(RAW_DIR, f"{measurement_id}.npz")
    np.savez_compressed(
        npz_path,
        t=np.asarray(waveform["t"], dtype=np.float32),
        rpm_inst=np.asarray(waveform["rpm_inst"], dtype=np.float32),
        Ax_g=np.asarray(waveform["Ax_g"], dtype=np.float32),
        Ay_g=np.asarray(waveform["Ay_g"], dtype=np.float32),
        Az_g=np.asarray(waveform["Az_g"], dtype=np.float32),
    )

    row = {
        "Measurement_ID": measurement_id,
        "Session_ID": meta.get("Session_ID", measurement_id),
        "Plummer_Block_ID": meta["Plummer_Block_ID"],
        "Timestamp": str(pd.Timestamp(meta["Timestamp"]).floor("s")),
        "Sensor_ID": meta.get("Sensor_ID", "UNKNOWN"),
        "Sampling_Frequency_Hz": float(meta["Sampling_Frequency_Hz"]),
        "Record_Duration_s": float(meta["Record_Duration_s"]),
        "Number_of_Samples": int(len(waveform["t"])),
        "RPM_mean": float(meta.get("RPM_mean", np.mean(waveform["rpm_inst"]))),
        "RPM_std": float(meta.get("RPM_std", np.std(waveform["rpm_inst"]))),
        "Bearing_Temperature_C": (float(meta["Bearing_Temperature_C"])
                                     if meta.get("Bearing_Temperature_C") is not None else None),
        "Raw_File": os.path.relpath(npz_path, project_root),
        "Data_Quality_Flag": None,  # not yet evaluated -- that's process_new_data.py's job
        "Data_Quality_Reasons": None,
        "Insufficient_Revolutions_Flag": None,
        "Processing_Status": "RAW_INGESTED",
    }

    conn = db.get_connection(project_root)
    db.init_schema(conn)
    col_list = ",".join(row.keys())
    placeholders = ",".join(["?"] * len(row))
    # Values are already forced to native Python types above (float/int/str/
    # None) -- passing numpy scalar types (e.g. numpy.float64) straight to
    # sqlite3 silently stores them as raw BLOB bytes instead of numbers,
    # with no error raised until something later tries to do arithmetic on
    # what it assumes is a number. Native-type conversion at the boundary
    # avoids that failure mode entirely.
    conn.execute(f"INSERT OR REPLACE INTO measurements ({col_list}) VALUES ({placeholders})",
                  tuple(row.values()))
    conn.commit()
    conn.close()

    return measurement_id


if __name__ == "__main__":
    # Self-test: simulate one new sensor reading arriving, using the SAME
    # physics engine as the rest of the project (not real sensor data --
    # proves the ingestion mechanics work correctly).
    import pandas as pd
    from src.data_generation.signal_physics import generate_session_waveform
    from src.utilities.config import load_config

    cfg = load_config()
    rng = np.random.default_rng(12345)
    wf = generate_session_waveform(27.7, 75, 4096, "Healthy", 0.0, rng)
    now = pd.Timestamp.now()
    meta = {
        "Measurement_ID": f"MEAS-INGEST-TEST-{now.strftime('%Y%m%d%H%M%S')}",
        "Plummer_Block_ID": "PB-01",
        "Timestamp": now,
        "Sampling_Frequency_Hz": 4096,
        "Record_Duration_s": 75,
        "Sensor_ID": "TEST-SENSOR-01",
        # A real sensor feed supplies temperature alongside vibration -- an
        # earlier version of this self-test omitted it, which produced NULL
        # temperature rows that then displayed as "nan degC" in the
        # dashboard. Supplying it here keeps the self-test representative
        # of the real data contract (RPM + Temperature + Ax/Ay/Az).
        "Bearing_Temperature_C": 51.8,
    }
    mid = ingest_raw_measurement(wf, meta)
    print(f"Ingested {mid} with Processing_Status=RAW_INGESTED, ready for process_new_data.py")
