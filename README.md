# PLUMULE VIBINSIGHT(TM)

Industrial Plummer-block vibration condition monitoring, signal processing,
and predictive-maintenance pipeline for the bucket-elevator head shaft at
IMFA, Cuttack (PB-01, PB-02, PB-03, ~27.7 rpm).

**Current status: SIMULATION_ONLY.** This repository runs end-to-end on
physics-based synthetic data that respects the REAL DATA CONTRACT confirmed
for the actual deployment: only `RPM`, `Bearing_Temperature_C`, `Ax_g`,
`Ay_g`, `Az_g`. No tachometer, no platform reference channel, no confirmed
bearing geometry. See `data/real_plant/README_REAL_DATA_SCHEMA.md` for how
this switches to real data with zero analytical code changes.

## Quick start

```bash
pip install -r requirements.txt --break-system-packages
python run_pipeline.py              # full run: generates data, runs everything
# or, if data already exists:
python run_pipeline.py --skip-data-gen
streamlit run dashboard/app.py      # interactive dashboard
pytest tests/ -v                    # 21 tests, all passing
```

One full `run_pipeline.py` run (with `--skip-data-gen`) takes ~25-30 seconds
and produces: the SESSION_FEATURE_TABLE, per-asset baselines, the anomaly
ensemble, TRACK B supervised-classification benchmark, health assessment,
maintenance recommendations, the SQLite database, 16 figures and 6 markdown
reports.

## Architecture (the "branched VS Code blocks" you asked for)

```
RAW (Ax/Ay/Az, RPM, Temp)  <- data/raw/synthetic_pilot/*.npz, never mutated
        |
   QUALITY GATE            <- src/quality/quality_gate.py       (GOOD/WARNING/REJECTED)
        |
   PREPROCESSING            <- src/preprocessing/preprocess.py   (detrend, filter -- copy only)
        |
   -----------------------------------------------
   |            |                |               |
TIME DOMAIN    FFT          ORDER (STEADY-       ENVELOPE / HILBERT
                             SPEED, avg RPM)      (bearing diagnostics)
   |            |                |               |
   src/features/time_domain_features.py   src/signal_processing/{fft_analysis,envelope_analysis}.py
   -----------------------------------------------
                    |
          FEATURE ENGINEERING        <- src/features/feature_engineering.py (159 features/session)
                    |
          BASELINE (per asset)       <- src/baseline/baseline_engineering.py
                    |
   -----------------------------------------------
   |                                              |
ANOMALY DETECTION (Track A)             SUPERVISED CLASSIFICATION (Track B,
src/ml/anomaly_detection.py             SIMULATION_ONLY benchmark, never
IsolationForest + PCA + robust Z,       mixed with Track A)
calibrated vs Track-B healthy pop.      src/ml/fault_classification.py
   -----------------------------------------------
                    |
     HEALTH ASSESSMENT + DIAGNOSTIC EVIDENCE   <- src/health/health_assessment.py
                    |
     MAINTENANCE RECOMMENDATIONS                <- src/maintenance/maintenance_engine.py
                    |
     DATABASE (SQLite) + DASHBOARD + REPORTS
     src/db/database.py, dashboard/app.py, src/reporting/
                    |
     MAINTENANCE FEEDBACK / ANNOTATION           <- dashboard "Annotation" tab
     (writes maintenance_feedback table -- future real-label ground truth)
```

Every stage is its own file/module (per the master brief's non-negotiable
branching philosophy: raw stays raw, FFT/order/envelope are parallel
branches, nothing destructively overwrites anything upstream of it).

## What's real vs. simulated right now

| Component | Status |
|---|---|
| Signal physics (shaft harmonics, bearing impulse trains, looseness/misalignment models) | Real code, synthetic input |
| FFT / DFT implementation | Validated against manual DFT (`tests/`) |
| Envelope bearing-defect recovery | Validated: recovers simulated BPFO/BPFI/BSF within tolerance |
| Bearing geometry (BPFO/BPFI/BSF/FTF) | `SYNTHETIC_BEARING_GEOMETRY` -- real geometry UNKNOWN/TO BE MEASURED |
| ISO 20816 severity zones | Not applied (`CONTEXT_ONLY`) -- shaft speed is below the standard's covered range |
| Track A (3-block pilot) | One day of synthetic sessions; baseline is `EARLY_DAY_PROXY_BASELINE` |
| Track B (fault-bank ML benchmark) | 315 synthetic samples, 7 classes, `SIMULATION_ONLY` -- not IMFA performance |
| Health assessment / maintenance engine | Real rule logic, running on synthetic evidence |
| Dashboard, database, reports | Fully functional, running on synthetic data |

## Validation highlight

The system was checked against the (synthetic) ground truth it was never
shown during health assessment:

| Asset | Injected condition | System diagnosis |
|---|---|---|
| PB-01 | Healthy | NORMAL |
| PB-02 | Developing outer-race bearing defect | HIGH_PRIORITY_REVIEW, Bearing-defect-like |
| PB-03 | Developing misalignment | HIGH_PRIORITY_REVIEW, Misalignment-like |

## Key files
- `config/project.yaml` -- every engineering parameter, in one place.
- `run_pipeline.py` -- the single entry point; same script runs on real data.
- `dashboard/app.py` -- Streamlit UI, including the maintenance **Annotation**
  form (Section 50 -- logs physical inspection findings as future ground truth).
- `reports/final_engineering_report.md`, `reports/executive_summary.md`,
  `reports/asset_reports/PB-0X_condition_report.md` -- generated deliverables.
- `data/real_plant/README_REAL_DATA_SCHEMA.md` -- exact steps for switching
  to real plant data.

## Known limitations (see `reports/final_engineering_report.md` Section 14)
- One day of data only -- no multi-week trend or RUL basis yet.
- Bearing geometry unconfirmed.
- No platform/structural reference channel -- structural-vibration
  hypotheses can be raised but never confirmed or excluded yet.
- All health/anomaly thresholds are SYNTHETIC CALIBRATION ONLY.
