"""Benchmark anomaly detectors across device roles: Statistical Robust Z-Score vs. Isolation Forest vs. PyTorch Autoencoder."""

import json
import numpy as np
from configs.settings import PROJECT_ROOT, get_settings
from netpulse.models.anomaly import (
    IsolationTreeEnsemble,
    PyTorchAutoencoderDetector,
    StatisticalRobustZDetector,
)
from netpulse.warehouse.duckdb_executor import DuckDBTelemetryWarehouse
from pipelines.train_models import FEATURE_COLS_ANOMALY


def _eval_binary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    f1 = (2 * prec * rec / max(1e-9, prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "false_alarm_rate": round(fpr, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _mean_detection_delay_sec(df_slice, y_pred: np.ndarray) -> float:
    delays = []
    for _, dev_df in df_slice.assign(pred=y_pred).groupby("device_id"):
        faults = dev_df[dev_df["fault_flag"] == 1]
        if faults.empty:
            continue
        start_ts = int(faults["window_start_epoch"].min())
        detected = faults[faults["pred"] == 1]
        if not detected.empty:
            delays.append(float(detected["window_start_epoch"].min() - start_ts))
    return round(float(np.mean(delays)), 1) if delays else -1.0


def run_benchmark() -> dict:
    settings = get_settings()
    if not settings.duckdb_path.exists():
        from pipelines.run_streaming_pipeline import run_pipeline

        run_pipeline()

    wh = DuckDBTelemetryWarehouse(db_path=settings.duckdb_path, sql_dir=settings.sql_dir)
    df = wh.compute_feature_table().fillna(0.0)

    cutoff_ts = float(np.quantile(df["window_start_epoch"], 0.40))
    train_df = df[(df["window_start_epoch"] <= cutoff_ts) & (df["fault_flag"] == 0)]
    eval_df = df[df["window_start_epoch"] > cutoff_ts].reset_index(drop=True)

    x_tr = train_df[FEATURE_COLS_ANOMALY].to_numpy(dtype=np.float32)
    x_ev = eval_df[FEATURE_COLS_ANOMALY].to_numpy(dtype=np.float32)
    y_ev = eval_df["fault_flag"].to_numpy(dtype=int)

    stat = StatisticalRobustZDetector()
    stat_preds = stat.predict(eval_df.to_dict(orient="records"))

    iforest = IsolationTreeEnsemble(n_trees=80, sample_size=min(256, len(x_tr)), contamination=0.04)
    iforest.fit(x_tr)
    if_preds = iforest.predict(x_ev)

    ae = PyTorchAutoencoderDetector(in_dim=len(FEATURE_COLS_ANOMALY), contamination=0.04)
    ae.fit(x_tr, epochs=40)
    ae_preds = ae.predict(x_ev)

    # Ensemble OR/majority fusion (Statistical + Autoencoder)
    ens_preds = ((stat_preds + if_preds + ae_preds) >= 2).astype(int)

    results = {
        "eval_windows": len(eval_df),
        "injected_fault_windows": int(np.sum(y_ev)),
        "detectors": {
            "statistical_robust_z": {**_eval_binary(y_ev, stat_preds), "mean_detection_delay_sec": _mean_detection_delay_sec(eval_df, stat_preds)},
            "isolation_forest_numpy": {**_eval_binary(y_ev, if_preds), "mean_detection_delay_sec": _mean_detection_delay_sec(eval_df, if_preds)},
            "pytorch_autoencoder": {**_eval_binary(y_ev, ae_preds), "mean_detection_delay_sec": _mean_detection_delay_sec(eval_df, ae_preds)},
            "majority_ensemble": {**_eval_binary(y_ev, ens_preds), "mean_detection_delay_sec": _mean_detection_delay_sec(eval_df, ens_preds)},
        },
        "by_device_role_majority_ensemble": {},
    }

    for role, grp in eval_df.assign(pred=ens_preds).groupby("device_role"):
        results["by_device_role_majority_ensemble"][str(role)] = _eval_binary(
            grp["fault_flag"].to_numpy(dtype=int), grp["pred"].to_numpy(dtype=int)
        )

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "anomaly_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
