# =============================================================================
# src/ml/anomaly_detection.py
#
# TRACK A anomaly detection ensemble (Sections 37-39).
#
# With only one day of pilot history, each asset's own baseline (n~7 GOOD
# sessions) is too small to train a standalone multivariate model. So the
# ensemble combines:
#   A. Robust per-asset Z-score  -- LOCAL evidence, asset's own baseline
#   B. Isolation Forest          -- GLOBAL evidence, trained on the broad
#                                    Track B "Healthy" population (many
#                                    virtual assets/RPM/temperature regimes)
#   C. PCA reconstruction error  -- GLOBAL evidence, same reference population
#
# B and C are trained on a TRAIN split of Track B Healthy samples and
# calibrated (rank -> percentile) on a held-out CALIBRATION split of the
# same population (grouped by virtual asset, so no leakage). This is
# SYNTHETIC CALIBRATION ONLY (Section 38) and must be redone against real
# plant baseline + maintenance evidence before operational use.
# =============================================================================
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utilities.config import PROJECT_ROOT
from src.baseline.baseline_engineering import BASELINE_KEY_FEATURES, STABLE_Z_SUMMARY_FEATURES


def _common_numeric_columns(pilot_df: pd.DataFrame, fault_bank_df: pd.DataFrame) -> list[str]:
    exclude_hints = ("Data_Quality", "Group_ID", "Dataset_Tag")
    leakage = {"Simulated_Severity"}
    a = set(pilot_df.select_dtypes(include=[np.number]).columns)
    b = set(fault_bank_df.select_dtypes(include=[np.number]).columns)
    common = a & b
    common = {c for c in common if c not in leakage and not any(h in c for h in exclude_hints)}
    # drop anything fully NaN in either frame (e.g. Ambient_Temperature_C)
    common = {c for c in common if not pilot_df[c].isna().all() and not fault_bank_df[c].isna().all()}
    return sorted(common)


class AnomalyEnsemble:
    def __init__(self, feature_cols: list[str]):
        self.feature_cols = feature_cols
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(n_estimators=300, contamination="auto", random_state=42)
        self.pca = PCA(n_components=0.90, random_state=42)
        self.calibration_if_scores = None
        self.calibration_pca_scores = None

    def fit(self, train_df: pd.DataFrame, calibration_df: pd.DataFrame):
        Xtr = self.imputer.fit_transform(train_df[self.feature_cols].to_numpy(dtype=np.float64))
        Xtr_s = self.scaler.fit_transform(Xtr)
        self.iso_forest.fit(Xtr_s)
        self.pca.fit(Xtr_s)

        Xcal = self.imputer.transform(calibration_df[self.feature_cols].to_numpy(dtype=np.float64))
        Xcal_s = self.scaler.transform(Xcal)
        self.calibration_if_scores = -self.iso_forest.score_samples(Xcal_s)
        self.calibration_pca_scores = self._pca_reconstruction_error(Xcal_s)
        return self

    def _pca_reconstruction_error(self, X_scaled: np.ndarray) -> np.ndarray:
        recon = self.pca.inverse_transform(self.pca.transform(X_scaled))
        return np.sum((X_scaled - recon) ** 2, axis=1)

    def _percentile_vs_calibration(self, value: float, calibration_scores: np.ndarray) -> float:
        return float(100.0 * np.mean(calibration_scores <= value))

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.imputer.transform(df[self.feature_cols].to_numpy(dtype=np.float64))
        Xs = self.scaler.transform(X)
        if_scores = -self.iso_forest.score_samples(Xs)
        pca_scores = self._pca_reconstruction_error(Xs)

        if_pct = np.array([self._percentile_vs_calibration(v, self.calibration_if_scores) for v in if_scores])
        pca_pct = np.array([self._percentile_vs_calibration(v, self.calibration_pca_scores) for v in pca_scores])

        out = df[["Measurement_ID", "Plummer_Block_ID", "Timestamp"]].copy()
        out["Anomaly_Score_IsolationForest"] = if_scores
        out["Anomaly_Score_PCA_ReconError"] = pca_scores
        out["Anomaly_Percentile_IsolationForest"] = if_pct
        out["Anomaly_Percentile_PCA"] = pca_pct
        out["Anomaly_Percentile_Global_Ensemble"] = (if_pct + pca_pct) / 2.0
        return out


def robust_z_local_evidence(feat_df_with_baseline: pd.DataFrame) -> pd.DataFrame:
    """LOCAL (asset-own-baseline) evidence: max absolute robust Z across the
    STABLE subset of key baseline features (amplitude/energy/temperature --
    not kurtosis/crest, which are unbounded and unstable at n~3 baseline
    samples) -- the per-asset counterpart to the global ensemble."""
    stable_cols = [f"{f}_RobustZ_vs_Baseline" for f in STABLE_Z_SUMMARY_FEATURES
                   if f"{f}_RobustZ_vs_Baseline" in feat_df_with_baseline.columns]
    all_cols = [f"{f}_RobustZ_vs_Baseline" for f in BASELINE_KEY_FEATURES
                if f"{f}_RobustZ_vs_Baseline" in feat_df_with_baseline.columns]
    out = feat_df_with_baseline[["Measurement_ID"]].copy()
    out["RobustZ_MaxAbs_LocalBaseline"] = feat_df_with_baseline[stable_cols].abs().max(axis=1)
    out["RobustZ_MeanAbs_LocalBaseline"] = feat_df_with_baseline[stable_cols].abs().mean(axis=1)
    # kept for diagnostic-evidence text (Section 48), not for the trigger score
    out["RobustZ_MaxAbs_IncludingShapeStats_Unbounded"] = feat_df_with_baseline[all_cols].abs().max(axis=1)
    return out


def run_anomaly_detection(pilot_feat_df_with_baseline: pd.DataFrame, fault_bank_df: pd.DataFrame,
                           cfg: dict) -> pd.DataFrame:
    healthy = fault_bank_df[fault_bank_df["Fault_Type"] == "Healthy"].copy()
    feature_cols = _common_numeric_columns(pilot_feat_df_with_baseline, healthy)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, cal_idx = next(gss.split(healthy, groups=healthy["Group_ID"]))
    train_df, cal_df = healthy.iloc[train_idx], healthy.iloc[cal_idx]
    print(f"Anomaly ensemble reference population: {len(train_df)} train / {len(cal_df)} calibration "
          f"Track-B healthy samples, {len(feature_cols)} shared features")

    ensemble = AnomalyEnsemble(feature_cols).fit(train_df, cal_df)

    usable = pilot_feat_df_with_baseline[pilot_feat_df_with_baseline["Data_Quality_Flag"] != "REJECTED"].copy()
    global_scores = ensemble.score(usable)
    local_scores = robust_z_local_evidence(usable)

    result = global_scores.merge(local_scores, on="Measurement_ID", how="left")

    thr = cfg["health_thresholds"]
    result["Anomaly_Flag_SYNTHETIC_CALIBRATION"] = pd.cut(
        result["Anomaly_Percentile_Global_Ensemble"],
        bins=[-0.01, thr["observe_anomaly_percentile"], thr["warning_anomaly_percentile"],
              thr["high_priority_anomaly_percentile"], 100.0],
        labels=["NORMAL", "OBSERVE", "WARNING", "HIGH_PRIORITY_REVIEW"],
    )
    return result, feature_cols


if __name__ == "__main__":
    from src.utilities.config import load_config
    from src.baseline.baseline_engineering import compute_asset_baselines, add_baseline_deviation_columns

    cfg = load_config()
    pilot = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "features", "session_features.csv"), parse_dates=["Timestamp"])
    fault_bank = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "features", "fault_bank_features.csv"))

    baselines = compute_asset_baselines(pilot)
    pilot_b = add_baseline_deviation_columns(pilot, baselines)

    result, feats = run_anomaly_detection(pilot_b, fault_bank, cfg)
    print(result[["Measurement_ID", "Plummer_Block_ID", "Anomaly_Percentile_Global_Ensemble",
                   "RobustZ_MaxAbs_LocalBaseline", "Anomaly_Flag_SYNTHETIC_CALIBRATION"]].to_string())
