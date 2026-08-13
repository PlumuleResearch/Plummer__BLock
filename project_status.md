# Project Status

Last full run: see `data/database/vibinsight.db -> processing_log` for the
exact Run_ID/timestamp of the most recent `run_pipeline.py` execution.
21/21 pytest tests passing (`pytest tests/ -v`).

## Scope actually built today (per your message, not the full 65-section brief)
- Real data contract narrowed to RPM + Bearing_Temperature_C + Ax/Ay/Az only
  (no platform reference, no tachometer, no confirmed bearing geometry).
- One day of synthetic pilot data (Track A) end-to-end: quality -> preprocess
  -> FFT/order/envelope -> features -> baseline -> anomaly -> health ->
  maintenance -> database -> dashboard -> reports.
- Track B synthetic fault-bank benchmark for supervised classification.
- NOT built this session: Track C (synthetic RUL/prognostics) -- explicitly
  out of scope per your instructions ("for now" the workflow you described
  stops at health assessment + maintenance recommendations). The module
  layout leaves room for it (`models/prognostics/`) when you want it.

## Acceptance checklist (adapted from the original 65-section brief)
- [x] Synthetic raw data generated (physics-based, not Faker) and preserved as .npz
- [x] FFT plots produced, with 1X-5X markers
- [x] DFT/FFT implementation validated against a manual DFT (exact match to 1e-12)
- [x] Spectral-leakage / Hann-window comparison figure generated
- [x] 1X/2X/3X tracking works at the low (~27.7 rpm) head-shaft speed, labelled
      STEADY_SPEED_ORDER_FEATURES (not true order tracking -- no tachometer)
- [x] BPFO/BPFI/BSF/FTF calculated for SYNTHETIC_BEARING_GEOMETRY
- [x] Envelope analysis recovers simulated BPFO/BPFI/BSF within tolerance (tested)
- [x] Data-quality faults detected (dropout -> REJECTED; rail-clipping,
      spikes, unstable RPM -> WARNING/REJECTED as appropriate)
- [x] Session feature table generated (159 features/session)
- [x] Asset-specific baselines generated (EARLY_DAY_PROXY_BASELINE, tagged as such)
- [x] Anomaly ensemble trained/tested without Track A/B leakage
- [x] Supervised fault model built on the SEPARATE Track B dataset only
- [x] Equipment health assessment produced, validated against synthetic ground truth
- [x] Maintenance recommendations generated with stated reasons
- [x] Dashboard runs (verified headlessly via streamlit.testing.v1.AppTest,
      zero exceptions across all 3 assets + Z-axis path)
- [x] SQLite database populated (9 tables)
- [x] Automated tests pass (21/21)
- [x] Final engineering report + executive summary + per-asset reports exist
- [x] All synthetic outputs explicitly labelled (SIMULATION_ONLY, SYNTHETIC
      ASSUMPTION, SYNTHETIC CALIBRATION ONLY, ENGINEERING_PRIOR, etc.)
- [x] No unsupported ISO severity zone presented (`ISO_Applicability_Status = CONTEXT_ONLY`)
- [x] No real fault diagnosis fabricated -- every output is on synthetic data
- [x] No RUL claim made (Track C not built this session)
- [ ] Track C (synthetic RUL/prognostics demonstration) -- deferred, not requested this session
- [ ] Real-data ingestion adapter script -- schema documented
      (`data/real_plant/README_REAL_DATA_SCHEMA.md`), adapter script itself
      to be written when the first real file actually arrives

## Bugs found and fixed during this build (kept for the record)
1. **Quality-gate clipping detector** initially flagged legitimate
   high-amplitude misalignment vibration as sensor clipping (amplitude
   threshold too close to genuine fault amplitudes). Fixed to detect actual
   ADC "rail" flatlining (repeated identical extreme values) instead of a
   bare magnitude threshold.
2. **Robust Z-score blow-up**: with only ~3 baseline sessions, MAD could be
   spuriously near-zero, sending (x-median)/MAD to absurd magnitudes (one
   case: 43,497). Fixed with a scale-relative MAD floor, and kurtosis/crest
   (inherently unbounded/unstable at small n) were separated out of the
   summary anomaly score into `STABLE_Z_SUMMARY_FEATURES`.
3. **pandas 3.x / PyArrow-backed columns** broke scikit-learn's fancy
   indexing inside `cross_val_predict`. Fixed by forcing plain numpy arrays
   before handing labels/groups/features to sklearn.
4. **XGBoost requires integer-encoded labels**; the other three models used
   string labels directly. Fixed with a `LabelEncoder` used only for XGBoost,
   decoded back to strings before aggregating results with the other models.
5. **Diagnostic evidence engine under-triggered misalignment**: the rule
   required 2X amplitude to cross the same 25% threshold as 1X, but the
   synthetic misalignment scenario's 2X sat at ~16-23% -- just under the bar
   -- causing PB-03 to be flagged HIGH_PRIORITY_REVIEW with "no specific
   mechanism indicated" instead of "Misalignment-like". Caught by checking
   the diagnosis against the known injected ground truth. Fixed by treating
   2X as supporting (lower-threshold) rather than gating evidence.
6. **`validate_defect_recovery` false positive on Healthy signal**: using
   the GLOBAL median of the envelope spectrum as the noise-floor reference
   let individual noise bins near an arbitrary target frequency exceed 3x
   that median purely by chance (heavy-tailed magnitude distribution over
   ~150,000 bins). Fixed by comparing against a LOCAL mean noise reference
   around the target frequency instead, with a higher detection multiple.

## Next real-world inputs (not requested now, for the record)
- Confirmed real bearing model/geometry (Nb, d, D, contact angle)
- Real raw Ax/Ay/Az feed
- Real RPM feed (tachometer would upgrade STEADY_SPEED_ORDER_FEATURES to
  true order tracking, but average-RPM-only also works)
- Real Bearing_Temperature_C feed
- Physical inspection findings, logged via the dashboard Annotation tab, to
  build real verified-label ground truth over time
