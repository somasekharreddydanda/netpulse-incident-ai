"""Train Anomaly Detectors (Isolation Forest, PyTorch Autoencoder) & Calibrated XGBoost Severity Scorer with MLflow."""

import json
import os
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import mlflow
import numpy as np
from configs.settings import PROJECT_ROOT, get_settings
from netpulse.models.anomaly import IsolationTreeEnsemble, PyTorchAutoencoderDetector
from netpulse.models.severity import (
    SeverityScoringEngine,
    build_telstra_style_disruption_tables,
    join_and_engineer_features,
)
from netpulse.warehouse.duckdb_executor import DuckDBTelemetryWarehouse


FEATURE_COLS_ANOMALY = [
    "avg_latency_ms",
    "avg_packet_loss_pct",
    "sum_interface_errors",
    "avg_cpu_pct",
    "avg_utilization_pct",
    "lag1_latency_ms",
    "ewma_latency_ms",
    "robust_z_latency",
]


def train_all() -> dict:
    settings = get_settings()
    if not settings.duckdb_path.exists():
        from pipelines.run_streaming_pipeline import run_pipeline

        run_pipeline()

    wh = DuckDBTelemetryWarehouse(db_path=settings.duckdb_path, sql_dir=settings.sql_dir)
    df = wh.compute_feature_table().fillna(0.0)

    # Train unsupervised detectors on early healthy window baseline (first 40% of timestamps)
    cutoff_ts = float(np.quantile(df["window_start_epoch"], 0.40))
    healthy_df = df[(df["window_start_epoch"] <= cutoff_ts) & (df["fault_flag"] == 0)]
    x_healthy = healthy_df[FEATURE_COLS_ANOMALY].to_numpy(dtype=np.float32)

    iforest = IsolationTreeEnsemble(n_trees=80, sample_size=min(256, len(x_healthy)), contamination=0.05)
    iforest.fit(x_healthy)

    autoenc = PyTorchAutoencoderDetector(in_dim=len(FEATURE_COLS_ANOMALY), contamination=0.05)
    autoenc.fit(x_healthy, epochs=40)

    # Train multi-table XGBoost Severity Scorer + Optuna + Calibration + TreeSHAP
    tables = build_telstra_style_disruption_tables(n_incidents=1500, seed=42)
    sev_df, sev_cols = join_and_engineer_features(tables)
    sev_engine = SeverityScoringEngine()
    sev_metrics = sev_engine.train(sev_df, sev_cols, n_trials=12)
    sev_engine.save(settings.artifacts_dir / "severity_model")

    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment("netpulse-incident-models")
    with mlflow.start_run(run_name="xgboost-severity-and-anomaly"):
        mlflow.log_params(sev_metrics["best_params"])
        mlflow.log_param("calibration_temperature", sev_metrics["calibration_temperature"])
        mlflow.log_metric("severity_test_accuracy", sev_metrics["test_accuracy"])
        mlflow.log_metric("severity_test_macro_f1", sev_metrics["test_macro_f1"])
        mlflow.log_metric("severity_calibrated_ece", sev_metrics["calibrated_ece"])

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "severity_training_report.json").write_text(json.dumps(sev_metrics, indent=2), encoding="utf-8")
    return sev_metrics


if __name__ == "__main__":
    print(json.dumps(train_all(), indent=2))
