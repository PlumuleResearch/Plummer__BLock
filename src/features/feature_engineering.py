# =============================================================================
# src/features/feature_engineering.py
#
# Orchestrates: quality gate -> preprocessing -> {time-domain, FFT, order,
# envelope} -> one SESSION_FEATURE_TABLE row (Section 34). This is the single
# function that turns one raw .npz + its metadata row into an ML-ready
# feature record, fully traceable back to Measurement_ID / Raw_File /
# Processing_Version.
# =============================================================================
from __future__ import annotations
import numpy as np

from src.quality.quality_gate import run_quality_gate
from src.preprocessing.preprocess import preprocess_session, PROCESSING_VERSION as PREP_VERSION
from src.signal_processing.fft_analysis import (
    one_sided_fft, dominant_frequency, spectral_descriptors, band_energy, extract_shaft_orders,
)
from src.signal_processing.envelope_analysis import envelope_spectrum, bearing_defect_features
from src.features.time_domain_features import time_domain_features, triaxial_features
from src.utilities.config import get_bearing_geometry, revolutions_in_window

FEATURE_ENGINEERING_VERSION = "feature_engineering_v1.0"


def build_session_feature_row(waveform: dict, meta: dict, cfg: dict) -> dict:
    row = {
        "Measurement_ID": meta["Measurement_ID"],
        "Session_ID": meta.get("Session_ID"),
        "Plummer_Block_ID": meta["Plummer_Block_ID"],
        "Timestamp": meta["Timestamp"],
        "Raw_File": meta.get("Raw_File"),
        "Processing_Version": PREP_VERSION,
        "Feature_Engineering_Version": FEATURE_ENGINEERING_VERSION,
    }

    # ---- 1. QUALITY GATE (must run before anything else) -------------------
    qc = run_quality_gate(waveform, meta, cfg)
    row["Data_Quality_Flag"] = qc["Data_Quality_Flag"]
    row["Data_Quality_Reasons"] = "; ".join(qc["Data_Quality_Reasons"])

    if qc["Data_Quality_Flag"] == "REJECTED":
        # REJECTED records must not enter baseline/training/health assessment.
        # We still record context so the rejection itself is auditable.
        row["RPM_mean"] = meta.get("RPM_mean")
        row["Bearing_Temperature_C"] = meta.get("Bearing_Temperature_C")
        return row

    fs = meta["Sampling_Frequency_Hz"]
    rpm_mean = float(np.mean(waveform["rpm_inst"]))
    rpm_std = float(np.std(waveform["rpm_inst"]))
    row["RPM_mean"] = rpm_mean
    row["RPM_std"] = rpm_std
    row["Bearing_Temperature_C"] = meta.get("Bearing_Temperature_C")
    row["Ambient_Temperature_C"] = meta.get("Ambient_Temperature_C")

    rev_window = revolutions_in_window(rpm_mean, meta["Record_Duration_s"])
    row["Revolutions_In_Window"] = rev_window
    row["Insufficient_Revolutions_Flag"] = bool(rev_window < cfg["acquisition"]["target_min_revolutions"])

    # ---- 2. PREPROCESSING ---------------------------------------------------
    proc = preprocess_session(waveform, fs=fs)

    # ---- 3. TIME DOMAIN + TRIAXIAL ------------------------------------------
    for axis, key in (("X", "Ax_g"), ("Y", "Ay_g"), ("Z", "Az_g")):
        row.update(time_domain_features(proc[key], axis))
    row.update(triaxial_features(proc["Ax_g"], proc["Ay_g"], proc["Az_g"]))

    # ---- 4. FFT / SHAFT ORDER (per axis) ------------------------------------
    bands = cfg["frequency_bands_hz"]
    for axis, key in (("X", "Ax_g"), ("Y", "Ay_g"), ("Z", "Az_g")):
        spec = one_sided_fft(proc[key], fs=fs)
        dom = dominant_frequency(spec["freq"], spec["amp"])
        desc = spectral_descriptors(spec["freq"], spec["amp"])
        orders = extract_shaft_orders(spec["freq"], spec["amp"], rpm_mean, rpm_std, spec["delta_f"])

        row[f"{axis}_Dominant_Frequency_Hz"] = dom["dominant_frequency_hz"]
        row[f"{axis}_Dominant_Amplitude_g"] = dom["dominant_amplitude_g"]
        row[f"{axis}_Spectral_Centroid_Hz"] = desc["spectral_centroid_hz"]
        row[f"{axis}_Spectral_Entropy"] = desc["spectral_entropy"]
        row[f"{axis}_Spectral_Energy"] = desc["spectral_energy"]
        row[f"{axis}_Significant_Peak_Count"] = desc["significant_peak_count"]
        row[f"{axis}_LowBand_Energy"] = band_energy(spec["freq"], spec["amp"], *bands["low_band"])
        row[f"{axis}_MidBand_Energy"] = band_energy(spec["freq"], spec["amp"], *bands["mid_band"])
        row[f"{axis}_HighBand_Energy"] = band_energy(spec["freq"], spec["amp"], *bands["high_band"])
        for n in range(1, 6):
            row[f"{axis}_{n}X_Amplitude_g"] = orders.get(f"{n}X_amplitude_g")
        row[f"{axis}_Ratio_2X_1X"] = orders.get("ratio_2X_1X")
        row[f"{axis}_Ratio_3X_1X"] = orders.get("ratio_3X_1X")

        if axis == "X":
            row["FFT_Delta_f_Hz"] = spec["delta_f"]
            row["FFT_Nyquist_Hz"] = spec["nyquist_hz"]

    # ---- 5. ENVELOPE / BEARING DIAGNOSTIC (radial axes: X and Y) -----------
    geo = get_bearing_geometry(cfg)
    bearing_freqs = geo.frequencies(rpm_mean)
    resonance_band = tuple(cfg["envelope_resonance_band_hz"])

    env_feats_by_axis = {}
    for axis, key in (("X", "Ax_g"), ("Y", "Ay_g")):
        env = envelope_spectrum(proc[key], fs=fs, resonance_band_hz=resonance_band)
        bfeat = bearing_defect_features(env, bearing_freqs, rpm_std)
        env_feats_by_axis[axis] = {
            "Envelope_RMS": env["envelope_rms"], "Envelope_Peak": env["envelope_peak"],
            "Envelope_Kurtosis": env["envelope_kurtosis"], "Envelope_Crest": env["envelope_crest"],
            "Envelope_Band_Energy": bfeat["envelope_band_energy"],
            "BPFO_Amp": bfeat.get("BPFO_amp"), "BPFI_Amp": bfeat.get("BPFI_amp"),
            "BSF_Amp": bfeat.get("BSF_amp"), "FTF_Amp": bfeat.get("FTF_amp"),
            "BPFO_x2_Amp": bfeat.get("BPFO_x2_amp"), "BPFI_x2_Amp": bfeat.get("BPFI_x2_amp"),
        }
        for k, v in env_feats_by_axis[axis].items():
            row[f"{axis}_{k}"] = v

    # take the stronger radial axis as the primary bearing-evidence channel
    row["Bearing_Evidence_Axis"] = "X" if env_feats_by_axis["X"]["Envelope_RMS"] >= env_feats_by_axis["Y"]["Envelope_RMS"] else "Y"
    row["Envelope_RMS_Max"] = max(env_feats_by_axis["X"]["Envelope_RMS"], env_feats_by_axis["Y"]["Envelope_RMS"])
    row["Envelope_Kurtosis_Max"] = max(env_feats_by_axis["X"]["Envelope_Kurtosis"], env_feats_by_axis["Y"]["Envelope_Kurtosis"])
    row["Sim_BPFO_Hz"] = bearing_freqs["BPFO"]
    row["Sim_BPFI_Hz"] = bearing_freqs["BPFI"]
    row["Sim_BSF_Hz"] = bearing_freqs["BSF"]
    row["Sim_FTF_Hz"] = bearing_freqs["FTF"]
    row["Bearing_Geometry_Status"] = geo.status

    return row


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.data_generation.signal_physics import generate_session_waveform
    from src.utilities.config import load_config
    import pandas as pd

    cfg = load_config()
    rng = np.random.default_rng(11)
    wf = generate_session_waveform(27.8, 75, 4096, "Outer_Race_Bearing", 0.7, rng)
    meta = {"Measurement_ID": "TEST-001", "Session_ID": "TEST", "Plummer_Block_ID": "PB-02",
            "Timestamp": "2026-08-10 00:00", "Sampling_Frequency_Hz": 4096, "Record_Duration_s": 75,
            "RPM_mean": 27.8, "Bearing_Temperature_C": 55.0, "Ambient_Temperature_C": None, "Raw_File": "test.npz"}
    row = build_session_feature_row(wf, meta, cfg)
    print(f"Feature row has {len(row)} fields")
    s = pd.Series(row)
    print(s[["Data_Quality_Flag", "X_RMS", "X_1X_Amplitude_g", "Envelope_RMS_Max", "X_BPFO_Amp", "Bearing_Evidence_Axis"]])
