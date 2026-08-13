# =============================================================================
# dashboard/app.py
#
# PLUMULE VIBINSIGHT(TM) -- local Streamlit dashboard (Section 52).
# Run with:  streamlit run dashboard/app.py
#
# Sections: Overview | Waveform | Spectrum | Bearing | Trends |
#           Structural Reference | Health Assessment | Maintenance |
#           Annotation (Section 50) | Model | Calibration
#
# ANNOTATION (Section 50): this is the answer to "I'm not sure how to do the
# annotation part." Annotation simply means logging what a technician found
# after physically checking a flagged Plummer block -- the "Annotation" tab
# below is a form that writes that finding into the maintenance_feedback
# table. Those rows are exactly the verified ground truth a future supervised
# model would eventually be allowed to train on (never before that).
# =============================================================================
import os
import sys
import json
import uuid
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utilities.config import PROJECT_ROOT, load_config, get_bearing_geometry
from src.db import database as db
from src.features.build_feature_table import load_raw_session
from src.preprocessing.preprocess import preprocess_session
from src.signal_processing.fft_analysis import one_sided_fft, extract_shaft_orders
from src.signal_processing.envelope_analysis import envelope_spectrum, bearing_defect_features

sys.path.insert(0, os.path.dirname(__file__))
from chart_theme import (
    STATUS_COLORS, ASSET_COLORS, AXIS_COLORS, DASHBOARD_CSS,
    waveform_chart, spectrum_chart, envelope_chart, trend_chart_multi_asset,
    condition_gauge, evidence_radar, status_badge_html, fleet_card_html,
)

st.set_page_config(page_title="PLUMULE VIBINSIGHT", layout="wide")
st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)
cfg = load_config()
THR = cfg["health_thresholds"]

# =============================================================================
# Plain-English interpretation helpers.
#
# These translate numbers the pipeline ALREADY computed (baseline percent-
# change columns, health thresholds from project.yaml) into short sentences,
# so a chart doesn't require the viewer to mentally compare a number against
# a threshold table. Nothing new is calculated here -- same SYNTHETIC
# CALIBRATION ONLY thresholds used everywhere else in this project.
# =============================================================================
SEVERITY_ICON = {"high": "\U0001F534", "warning": "\U0001F7E0", "observe": "\U0001F7E1",
                  "normal": "\U0001F7E2", "unknown": "\u26AA"}


def interpret_pct_change(value, thr=THR, rising_label="higher", falling_label="lower"):
    """(severity_key, sentence) for a *_PctChange_vs_Baseline value."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown", "No baseline comparison available yet for this reading."
    a = abs(value)
    direction = rising_label if value > 0 else falling_label
    if a >= thr["high_priority_baseline_pct_change"]:
        return "high", f"{a:.0f}% {direction} than this asset's own baseline -- a large deviation."
    if a >= thr["warning_baseline_pct_change"]:
        return "warning", f"{a:.0f}% {direction} than this asset's own baseline -- a notable deviation worth watching."
    if a >= thr["observe_baseline_pct_change"]:
        return "observe", f"{a:.0f}% {direction} than this asset's own baseline -- mild, could still be normal variability."
    return "normal", f"{a:.0f}% {direction} than this asset's own baseline -- close to normal."


def show_interpretation(value, label, thr=THR, **kwargs):
    sev, sentence = interpret_pct_change(value, thr, **kwargs)
    st.markdown(f"{SEVERITY_ICON[sev]} **{label}:** {sentence}")
    return sev


def interpret_trend(series: pd.Series, unit: str = "", higher_is_concern: bool = True) -> str:
    s = series.dropna()
    if len(s) < 2:
        return "Not enough sessions yet today to describe a trend."
    first, last = float(s.iloc[0]), float(s.iloc[-1])
    if first == 0:
        pct = None
    else:
        pct = 100.0 * (last - first) / abs(first)
    if last > first:
        direction = "risen"
    elif last < first:
        direction = "fallen"
    else:
        direction = "stayed flat"
    concern = ""
    if higher_is_concern and pct is not None and last > first and pct > THR["observe_baseline_pct_change"]:
        concern = " -- worth continued monitoring."
    pct_txt = f" ({pct:+.0f}%)" if pct is not None else ""
    return f"Has {direction} from {first:.4g}{unit} to {last:.4g}{unit} across today's sessions{pct_txt}{concern}"


def _fmt(value, fmt="{:.1f}", suffix="", fallback="\u2014"):
    """Never render a raw 'nan' or 'None' to the user. A genuinely missing
    value (e.g. a sensor reading that arrived without a temperature
    channel) should read as an em-dash, not leak numpy's nan into the UI."""
    if value is None:
        return fallback
    try:
        if isinstance(value, float) and np.isnan(value):
            return fallback
        return fmt.format(value) + suffix
    except (ValueError, TypeError):
        return fallback


@st.cache_data(ttl=30)
def load_data():
    conn = db.get_connection(PROJECT_ROOT)
    meas = pd.read_sql("SELECT * FROM measurements", conn)
    feats_raw = pd.read_sql("SELECT * FROM features_session", conn)
    baseline = pd.read_sql("SELECT * FROM baseline_stats", conn)
    anomaly = pd.read_sql("SELECT * FROM anomaly_scores", conn)
    health = pd.read_sql("SELECT * FROM health_assessment", conn)
    maint = pd.read_sql("SELECT * FROM maintenance_recommendations", conn)
    model_reg = pd.read_sql("SELECT * FROM model_registry", conn)
    feedback = pd.read_sql("SELECT * FROM maintenance_feedback", conn)
    try:
        calibration_log = pd.read_sql(
            "SELECT * FROM threshold_calibration WHERE Run_ID = (SELECT Run_ID FROM processing_log ORDER BY Timestamp DESC LIMIT 1)",
            conn)
    except Exception:
        calibration_log = pd.DataFrame()
    conn.close()

    feat_rows = [json.loads(j) for j in feats_raw["feature_json"]]
    feat_df = pd.DataFrame(feat_rows)
    return meas, feat_df, baseline, anomaly, health, maint, model_reg, feedback, calibration_log


def _load_raw_or_warn(raw_row):
    """
    Loads a raw waveform, or shows an explanatory message instead of
    crashing. Raw .npz files can legitimately be absent -- e.g. the
    distributed package ships only a sample to keep size down, or a file
    was archived off. The dashboard's DB-driven tabs stay fully usable in
    that case, so a missing waveform should degrade only the tabs that
    genuinely need it.
    """
    path_rel = raw_row["Raw_File"]
    full_path = os.path.join(PROJECT_ROOT, path_rel)
    if not os.path.exists(full_path):
        st.warning(
            f"Raw waveform file not available for this measurement "
            f"(`{path_rel}`).\n\n"
            f"This tab needs the raw signal; the Overview, Trends, Health Assessment, "
            f"Maintenance and Calibration tabs all work without it.\n\n"
            f"**To generate the raw files:** run `python run_pipeline.py` "
            f"(without `--skip-data-gen`) -- fully reproducible from the fixed seed."
        )
        return None
    return load_raw_session(path_rel)


if not os.path.exists(os.path.join(PROJECT_ROOT, "data", "database", "vibinsight.db")):
    st.error("No database found. Run `python run_pipeline.py` first.")
    st.stop()

meas, feat_df, baseline_df, anomaly_df, health_df, maint_df, model_reg, feedback_df, calibration_log = load_data()
assets = sorted(meas["Plummer_Block_ID"].unique())

st.title("PLUMULE VIBINSIGHT\u2122")
st.caption("SIMULATION_ONLY demonstration run on physics-based synthetic data. "
           "No real IMFA plant measurements are used in this run.")

# ---------------------------------------------------------- Fleet overview -
# Always-visible at-a-glance strip across ALL assets, regardless of which
# one is selected in the sidebar below -- the "premium dashboard" view a
# reliability engineer would want before drilling into one asset's detail.
fleet_cols = st.columns(len(assets))
for i, a in enumerate(assets):
    h = health_df[health_df["Plummer_Block_ID"] == a].sort_values("Timestamp")
    f = feat_df[feat_df["Plummer_Block_ID"] == a].sort_values("Timestamp")
    if len(h) and len(f):
        hr, fr = h.iloc[-1], f.iloc[-1]
        with fleet_cols[i]:
            st.markdown(fleet_card_html(a, hr["Condition_State"], hr["Probable_Mechanism"],
                                          hr["Demo_Condition_Index_0_100"], fr.get("RPM_mean", np.nan),
                                          fr.get("Bearing_Temperature_C", np.nan)),
                         unsafe_allow_html=True)
st.write("")

with st.sidebar:
    st.header("Selectors")
    asset = st.selectbox("Asset", assets)
    asset_meas = meas[meas["Plummer_Block_ID"] == asset].sort_values("Timestamp")
    meas_id = st.selectbox("Measurement", asset_meas["Measurement_ID"].tolist(),
                             index=len(asset_meas) - 1 if len(asset_meas) else 0)
    axis_choice = st.radio("Axis (waveform/spectrum tabs)", ["X", "Y", "Z"], horizontal=True)

tabs = st.tabs(["Overview", "Waveform", "Spectrum", "Bearing", "Trends",
                 "Structural Reference", "Health Assessment", "Maintenance",
                 "Annotation", "Model", "Calibration"])

# ---------------------------------------------------------------- Overview -
with tabs[0]:
    st.subheader(f"Overview -- {asset}")
    row_f = feat_df[feat_df["Measurement_ID"] == meas_id]
    row_h = health_df[health_df["Measurement_ID"] == meas_id]
    row_a = anomaly_df[anomaly_df["Measurement_ID"] == meas_id]

    left, right = st.columns([2, 1])
    with left:
        c1, c2, c3 = st.columns(3)
        if len(row_f):
            r = row_f.iloc[0]
            c1.metric("Data Quality", r.get("Data_Quality_Flag", "N/A"))
            c2.metric("RPM (mean)", _fmt(r.get("RPM_mean"), "{:.2f}"))
            c3.metric("Bearing Temp (\u00b0C)", _fmt(r.get("Bearing_Temperature_C"), "{:.1f}"))
        if len(row_h):
            h = row_h.iloc[0]
            st.markdown(status_badge_html(h["Condition_State"]), unsafe_allow_html=True)
            st.write(f"**Probable mechanism:** {h['Probable_Mechanism']}  \u00b7  confidence: {h['Mechanism_Confidence']}")
            st.caption(h["Confidence_Note"])
    with right:
        idx_val = row_h.iloc[0]["Demo_Condition_Index_0_100"] if len(row_h) else None
        state_val = row_h.iloc[0]["Condition_State"] if len(row_h) else "NORMAL"
        st.plotly_chart(condition_gauge(idx_val, state_val), width='stretch',
                          config={"displayModeBar": False})
        st.caption("Condition Index (0-100) -- SIMULATION-ONLY calibration")

    if len(row_f):
        r = row_f.iloc[0]
        rms_sev, rms_txt = interpret_pct_change(r.get("RMS_Resultant_PctChange_vs_Baseline"))
        env_sev, env_txt = interpret_pct_change(r.get("Envelope_RMS_Max_PctChange_vs_Baseline"))
        mech = row_h.iloc[0]["Probable_Mechanism"] if len(row_h) else "N/A"
        mech_txt = (f" A pattern consistent with **{mech}** is present."
                     if mech not in ("N/A", "No specific mechanism indicated") else "")
        overall_icon = SEVERITY_ICON[max(rms_sev, env_sev, key=lambda k: ["unknown", "normal", "observe", "warning", "high"].index(k))]
        st.info(
            f"{overall_icon} **In plain terms:** Overall vibration (RMS) is {rms_txt} "
            f"Bearing-impact energy (envelope) is {env_txt}{mech_txt}"
        )

    st.markdown("#### All sessions today for this asset")
    disp_cols = ["Measurement_ID", "Timestamp", "Data_Quality_Flag", "RPM_mean", "Bearing_Temperature_C"]
    st.dataframe(feat_df[feat_df["Plummer_Block_ID"] == asset][disp_cols].sort_values("Timestamp"),
                  width='stretch', hide_index=True)

# --------------------------------------------------------------- Waveform -
with tabs[1]:
    st.subheader(f"Raw Waveform -- {meas_id}")
    raw_row = meas[meas["Measurement_ID"] == meas_id]
    wf = _load_raw_or_warn(raw_row.iloc[0]) if len(raw_row) else None
    if wf is not None:
        n_show = int(5 * raw_row.iloc[0]["Sampling_Frequency_Hz"])
        key = {"X": "Ax_g", "Y": "Ay_g", "Z": "Az_g"}[axis_choice]
        fig = waveform_chart(wf["t"][:n_show], wf[key][:n_show], axis_choice, AXIS_COLORS[axis_choice])
        st.plotly_chart(fig, width='stretch', config={"displayModeBar": True, "displaylogo": False})
        st.caption("First 5 seconds shown \u00b7 hover to inspect \u00b7 drag to zoom. X=Horizontal, Y=Vertical, Z=Axial.")

        row_f = feat_df[feat_df["Measurement_ID"] == meas_id]
        if len(row_f):
            pct_col = f"{axis_choice}_RMS_PctChange_vs_Baseline"
            show_interpretation(row_f.iloc[0].get(pct_col), f"{axis_choice}-axis RMS vs baseline")

# --------------------------------------------------------------- Spectrum -
with tabs[2]:
    st.subheader(f"FFT Spectrum -- {meas_id} -- axis {axis_choice}")
    raw_row = meas[meas["Measurement_ID"] == meas_id]
    wf = _load_raw_or_warn(raw_row.iloc[0]) if len(raw_row) else None
    if wf is not None:
        fs = raw_row.iloc[0]["Sampling_Frequency_Hz"]
        proc = preprocess_session(wf, fs=fs)
        key = {"X": "Ax_g", "Y": "Ay_g", "Z": "Az_g"}[axis_choice]
        spec = one_sided_fft(proc[key], fs=fs)
        rpm_mean, rpm_std = float(np.mean(wf["rpm_inst"])), float(np.std(wf["rpm_inst"]))
        orders = extract_shaft_orders(spec["freq"], spec["amp"], rpm_mean, rpm_std, spec["delta_f"])
        fig = spectrum_chart(spec["freq"], spec["amp"], orders)
        st.plotly_chart(fig, width='stretch', config={"displayModeBar": True, "displaylogo": False})
        st.caption(f"delta_f={spec['delta_f']:.3f} Hz | STEADY_SPEED_ORDER_FEATURES (average-RPM basis, no tachometer)")
        cols = st.columns(5)
        for i, n in enumerate(range(1, 6)):
            cols[i].metric(f"{n}X amp (g)", f"{orders.get(f'{n}X_amplitude_g', float('nan')):.5f}")

        row_f = feat_df[feat_df["Measurement_ID"] == meas_id]
        if len(row_f) and axis_choice in ("X", "Y"):
            r = row_f.iloc[0]
            show_interpretation(r.get(f"{axis_choice}_1X_Amplitude_g_PctChange_vs_Baseline"), "1X amplitude vs baseline")
            show_interpretation(r.get(f"{axis_choice}_2X_Amplitude_g_PctChange_vs_Baseline"), "2X amplitude vs baseline")
            st.caption("1X-elevated-alone often points toward imbalance-like patterns; 1X+2X+axial together "
                        "toward misalignment-like patterns -- see the Health Assessment tab for the actual evidence engine.")
        elif axis_choice == "Z":
            st.caption("Baseline comparison for shaft-order amplitude is tracked for X/Y (radial) axes; "
                        "Z (axial) is tracked via RMS instead -- see the Waveform tab.")

# ----------------------------------------------------------------- Bearing -
with tabs[3]:
    st.subheader(f"Envelope / Bearing Diagnostics -- {meas_id}")
    st.info("Bearing geometry is SYNTHETIC_BEARING_GEOMETRY -- not the confirmed real bearing.")
    raw_row = meas[meas["Measurement_ID"] == meas_id]
    wf = _load_raw_or_warn(raw_row.iloc[0]) if len(raw_row) else None
    if wf is not None:
        fs = raw_row.iloc[0]["Sampling_Frequency_Hz"]
        proc = preprocess_session(wf, fs=fs)
        key = {"X": "Ax_g", "Y": "Ay_g", "Z": "Az_g"}[axis_choice if axis_choice != "Z" else "X"]
        rpm_mean = float(np.mean(wf["rpm_inst"]))
        geo = get_bearing_geometry(cfg)
        bf = geo.frequencies(rpm_mean)
        env = envelope_spectrum(proc[key], fs=fs, resonance_band_hz=tuple(cfg["envelope_resonance_band_hz"]))

        chart_col, radar_col = st.columns([2, 1])
        with chart_col:
            fig = envelope_chart(env["freq"], env["amp"], bf)
            st.plotly_chart(fig, width='stretch', config={"displayModeBar": True, "displaylogo": False})
        with radar_col:
            row_f = feat_df[feat_df["Measurement_ID"] == meas_id]
            if len(row_f):
                r = row_f.iloc[0]
                def _norm(v, scale):
                    if v is None or (isinstance(v, float) and np.isnan(v)):
                        return 0.0
                    return float(np.clip(abs(v) / scale, 0, 1))
                signals = {
                    "1X": _norm(r.get("X_1X_Amplitude_g_PctChange_vs_Baseline"), 120),
                    "2X": _norm(r.get("X_2X_Amplitude_g_PctChange_vs_Baseline"), 120),
                    "Axial": _norm(r.get("Z_RMS_PctChange_vs_Baseline"), 120),
                    "Envelope": _norm(r.get("Envelope_RMS_Max_PctChange_vs_Baseline"), 120),
                    "Kurtosis": _norm(r.get("X_Kurtosis"), 5),
                }
                st.plotly_chart(evidence_radar(signals), width='stretch', config={"displayModeBar": False})
                st.caption("Evidence radar -- how far each diagnostic signal sits from baseline (normalized).")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("FTF (Hz)", f"{bf['FTF']:.3f}")
        c2.metric("BPFO (Hz)", f"{bf['BPFO']:.3f}")
        c3.metric("BPFI (Hz)", f"{bf['BPFI']:.3f}")
        c4.metric("BSF (Hz)", f"{bf['BSF']:.3f}")
        st.metric("Envelope RMS (g)", f"{env['envelope_rms']:.5f}")

        row_f = feat_df[feat_df["Measurement_ID"] == meas_id]
        if len(row_f):
            r = row_f.iloc[0]
            sev = show_interpretation(r.get("Envelope_RMS_Max_PctChange_vs_Baseline"), "Envelope RMS (bearing-impact energy) vs baseline")
            if sev in ("warning", "high"):
                st.caption("Elevated envelope energy, on its own, is *consistent with* a developing bearing defect -- "
                            "not a confirmed diagnosis. BPFO/BPFI/BSF markers above are computed from "
                            "SYNTHETIC_BEARING_GEOMETRY, not the confirmed real bearing.")

# ------------------------------------------------------------------ Trends -
with tabs[4]:
    st.subheader(f"Within-Day Trends -- {asset}")
    st.caption("One-day demo. Not a substitute for multi-week trending -- see project_status.md. "
               "Shaded bands mark OBSERVE/WARNING/HIGH_PRIORITY zones (SYNTHETIC CALIBRATION ONLY).")
    a_df = feat_df[feat_df["Plummer_Block_ID"] == asset].sort_values("Timestamp")
    anomaly_a = anomaly_df[anomaly_df["Plummer_Block_ID"] == asset].sort_values("Measurement_ID")

    if len(a_df):
        st.plotly_chart(trend_chart_multi_asset(a_df, "RMS_Resultant", "RMS Resultant", unit="g"),
                          width='stretch', config={"displayModeBar": False})
        st.caption(interpret_trend(a_df["RMS_Resultant"], unit="g"))

        st.plotly_chart(trend_chart_multi_asset(a_df, "Envelope_RMS_Max", "Envelope RMS max(X,Y)", unit="g"),
                          width='stretch', config={"displayModeBar": False})
        st.caption(interpret_trend(a_df["Envelope_RMS_Max"], unit="g"))

        st.plotly_chart(trend_chart_multi_asset(a_df, "Bearing_Temperature_C", "Bearing Temperature", unit="\u00b0C"),
                          width='stretch', config={"displayModeBar": False})
        st.caption(interpret_trend(a_df["Bearing_Temperature_C"], unit="\u00b0C"))
    if len(anomaly_a):
        merged_t = anomaly_a.merge(a_df[["Measurement_ID", "Timestamp"]], on="Measurement_ID")
        anomaly_thresholds = {"observe": THR["observe_anomaly_percentile"], "warning": THR["warning_anomaly_percentile"],
                                "high_priority": THR["high_priority_anomaly_percentile"]}
        st.plotly_chart(
            trend_chart_multi_asset(merged_t, "Anomaly_Percentile_Global_Ensemble", "Anomaly Percentile",
                                      unit="th pct", thresholds=anomaly_thresholds),
            width='stretch', config={"displayModeBar": False})
        st.caption(interpret_trend(merged_t["Anomaly_Percentile_Global_Ensemble"], unit="th pct"))

# ------------------------------------------------------ Structural Reference -
with tabs[5]:
    st.subheader("Structural / Platform Reference")
    st.warning("INSUFFICIENT_REFERENCE_DATA: no platform/structural reference channel exists in the "
               "current real data contract (RPM, Temperature, Ax/Ay/Az only). Structural-vibration "
               "hypotheses can be raised as evidence but never confirmed or excluded until a reference "
               "sensor is added.")

# ------------------------------------------------------- Health Assessment -
with tabs[6]:
    st.subheader(f"Health Assessment -- {asset}")
    h_a = health_df[health_df["Plummer_Block_ID"] == asset].sort_values("Timestamp")
    st.dataframe(h_a[["Measurement_ID", "Timestamp", "Condition_State", "Demo_Condition_Index_0_100",
                        "Probable_Mechanism", "Mechanism_Confidence", "Evidence_For", "Evidence_Against"]],
                  width='stretch', hide_index=True)
    st.caption("Demo_Condition_Index_0_100 is a SIMULATION-ONLY calibrated indicator, not a Validated_Health_Index.")

# ------------------------------------------------------------- Maintenance -
with tabs[7]:
    st.subheader(f"Maintenance Recommendations -- {asset}")
    m_a = maint_df[maint_df["Plummer_Block_ID"] == asset].sort_values("Timestamp")
    if len(m_a):
        latest = m_a.iloc[-1]
        st.markdown(status_badge_html(latest["Condition_State"]), unsafe_allow_html=True)
        st.markdown(f"**Probable mechanism:** {latest['Probable_Mechanism']}")
        st.markdown("**Recommended actions:**")
        for a in latest["Recommended_Actions"].split(" | "):
            st.markdown(f"- {a}")
        st.caption(f"Reason: {latest['Reason']}")
    st.markdown("---")
    st.dataframe(m_a[["Measurement_ID", "Timestamp", "Condition_State", "Recommended_Actions"]],
                  width='stretch', hide_index=True)

# --------------------------------------------------------------- Annotation -
with tabs[8]:
    st.subheader("Maintenance Feedback / Annotation")
    st.markdown(
        "This is the answer to *'I'm not sure how to do the annotation part.'* "
        "**Annotation = logging what a technician physically found** after checking "
        "a flagged Plummer block. Fill this in after an inspection. These rows "
        "become the verified ground truth a future supervised model is allowed to "
        "train on -- never before real verified labels like this exist."
    )
    with st.form("annotation_form"):
        c1, c2 = st.columns(2)
        insp_asset = c1.selectbox("Asset", assets, key="insp_asset")
        insp_meas = c2.selectbox("Related Measurement_ID (optional)",
                                    ["(none)"] + meas[meas["Plummer_Block_ID"] == insp_asset]["Measurement_ID"].tolist())
        insp_date = st.date_input("Inspection date", value=datetime.now())
        analyst_hyp = st.text_input("Analyst hypothesis before inspection (optional)")
        physical_finding = st.text_area("Physical finding (what did the technician actually see/measure?)")
        verified_fault = st.selectbox("Verified fault type", [
            "Healthy / No fault found", "Imbalance", "Misalignment", "Mechanical_Looseness",
            "Outer_Race_Bearing", "Inner_Race_Bearing", "Rolling_Element_Bearing",
            "Structural", "Other / Inconclusive"])
        c3, c4, c5 = st.columns(3)
        lube_finding = c3.text_input("Lubrication finding")
        align_finding = c4.text_input("Alignment finding")
        fastener_finding = c5.text_input("Fastener finding")
        bearing_condition = st.text_input("Bearing condition (if inspected)")
        action_taken = st.text_area("Action taken")
        c6, c7 = st.columns(2)
        bearing_replaced = c6.checkbox("Bearing replaced?")
        downtime_hours = c7.number_input("Downtime (hours)", min_value=0.0, step=0.5)
        parts_replaced = st.text_input("Parts replaced (if any)")
        post_result = st.text_area("Post-maintenance result / follow-up reading")
        comments = st.text_area("Comments")
        submitted = st.form_submit_button("Log annotation")

        if submitted:
            entry = {
                "Inspection_ID": f"INSP-{uuid.uuid4().hex[:8].upper()}",
                "Asset_ID": insp_asset,
                "Measurement_ID": None if insp_meas == "(none)" else insp_meas,
                "Inspection_Date": str(insp_date),
                "Analyst_Hypothesis": analyst_hyp,
                "Physical_Finding": physical_finding,
                "Verified_Fault_Type": verified_fault,
                "Lubrication_Finding": lube_finding,
                "Alignment_Finding": align_finding,
                "Fastener_Finding": fastener_finding,
                "Bearing_Condition": bearing_condition,
                "Action_Taken": action_taken,
                "Bearing_Replaced": int(bearing_replaced),
                "Parts_Replaced": parts_replaced,
                "Downtime_Hours": downtime_hours,
                "Post_Maintenance_Result": post_result,
                "Comments": comments,
                "Logged_At": str(datetime.now()),
            }
            conn = db.get_connection(PROJECT_ROOT)
            db.log_maintenance_feedback(conn, entry)
            conn.close()
            st.success(f"Logged {entry['Inspection_ID']} for {insp_asset}.")
            st.cache_data.clear()

    st.markdown("---")
    st.markdown("**Logged inspections so far**")
    st.dataframe(feedback_df, width='stretch', hide_index=True)

# -------------------------------------------------------------------- Model -
with tabs[9]:
    st.subheader("Model Registry")
    st.dataframe(model_reg, width='stretch', hide_index=True)
    st.caption("Synthetic_or_Real=SYNTHETIC models are TRACK B benchmark models only -- "
               "never IMFA plant performance claims. See reports/final_engineering_report.md Section 9.")

# ------------------------------------------------------------- Calibration -
with tabs[10]:
    st.subheader("Automatic Threshold Calibration")
    st.markdown(
        "This runs **automatically every time the pipeline executes** -- no manual step. "
        "As real confirmed-healthy sessions accumulate, thresholds switch from a guessed "
        "default to one calculated from this asset's own observed natural variability. "
        "See `src/baseline/auto_calibration.py`."
    )
    if len(calibration_log):
        n_cal = (calibration_log["Source"] == "CALIBRATED").sum()
        n_pending = (calibration_log["Source"] == "PENDING_REVIEW").sum() if "PENDING_REVIEW" in calibration_log["Source"].values else 0
        n_total = len(calibration_log)
        pct = 100 * n_cal / n_total if n_total else 0
        m1, m2, m3 = st.columns(3)
        m1.metric("Calibrated from real data", f"{n_cal} / {n_total}", f"{pct:.0f}%")
        m2.metric("Pending human review", n_pending)
        m3.metric("Default fallback", n_total - n_cal - n_pending)

        asset_filter = st.selectbox("Asset", ["All"] + sorted(calibration_log["Plummer_Block_ID"].unique()), key="calib_asset")
        show = calibration_log if asset_filter == "All" else calibration_log[calibration_log["Plummer_Block_ID"] == asset_filter]
        st.dataframe(
            show[["Plummer_Block_ID", "Feature", "Tier", "Threshold_Pct", "Source", "N_Samples"]].sort_values(
                ["Plummer_Block_ID", "Feature", "Tier"]),
            width='stretch', hide_index=True,
        )
        st.caption(
            "Source=DEFAULT_FALLBACK means not enough real GOOD-quality sessions exist yet for that "
            "(asset, feature, severity tier) combination -- observe needs >=15 samples, warning >=40, "
            "high_priority >=200. Source=CALIBRATED means the threshold was computed from this asset's "
            "own accumulated real history. Source=PENDING_REVIEW means a recalibration attempt moved the "
            "threshold more than 2x from its last trusted value and was held back for human review."
        )
    else:
        st.info("No calibration log found for the most recent run. Run `python run_pipeline.py` to generate one.")
