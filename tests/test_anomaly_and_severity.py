"""Tests for Isolation Forest, PyTorch Autoencoder & Calibrated XGBoost+TreeSHAP severity model."""

import numpy as np
from netpulse.models.anomaly import IsolationTreeEnsemble, PyTorchAutoencoderDetector
from netpulse.models.severity import (
    SeverityScoringEngine,
    build_telstra_style_disruption_tables,
    join_and_engineer_features,
)


def test_anomaly_detectors_separate_injected_spikes() -> None:
    rng = np.random.default_rng(7)
    x_normal = rng.normal(loc=0.0, scale=0.4, size=(120, 6)).astype(np.float32)
    x_anomalies = rng.normal(loc=5.5, scale=0.6, size=(12, 6)).astype(np.float32)

    iforest = IsolationTreeEnsemble(n_trees=40, sample_size=64, contamination=0.05, seed=7).fit(x_normal)
    assert float(iforest.score_samples(x_anomalies).mean()) > float(iforest.score_samples(x_normal).mean())
    assert int(iforest.predict(x_anomalies).sum()) >= 10

    ae = PyTorchAutoencoderDetector(in_dim=6, contamination=0.05, seed=7).fit(x_normal, epochs=25)
    assert float(ae.score_samples(x_anomalies).mean()) > float(ae.score_samples(x_normal).mean()) * 5.0
    assert int(ae.predict(x_anomalies).sum()) >= 10


def test_xgboost_severity_calibration_and_treeshap() -> None:
    tables = build_telstra_style_disruption_tables(n_incidents=600, seed=42)
    df, cols = join_and_engineer_features(tables)
    engine = SeverityScoringEngine()
    metrics = engine.train(df, cols, n_trials=4)
    assert metrics["test_macro_f1"] >= 0.70
    assert len(metrics["global_shap_importance"]) == len(cols)

    sample = df.iloc[-1].to_dict()
    explained = engine.explain_instance(sample)
    assert explained["severity_label"] in {"Minor", "Moderate", "Critical"}
    assert abs(sum(explained["calibrated_probabilities"].values()) - 1.0) < 1e-2
    assert len(explained["top_shap_drivers"]) == 5
