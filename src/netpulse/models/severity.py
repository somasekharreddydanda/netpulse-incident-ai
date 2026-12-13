"""Multi-table disruption severity scoring: XGBoost + Optuna HPO + Calibration + Exact TreeSHAP."""

import json
from pathlib import Path
from typing import Any
import numpy as np
import optuna
import pandas as pd
from scipy.optimize import minimize
import xgboost as xgb


SEVERITY_LABELS = {0: "Minor", 1: "Moderate", 2: "Critical"}


def build_telstra_style_disruption_tables(n_incidents: int = 1500, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Generate clean multi-table Telstra-schema disruption datasets (events, logs, resources, severity)."""
    rng = np.random.default_rng(seed)
    ids = [f"INC-{10000 + i}" for i in range(n_incidents)]
    timestamps = np.arange(1_700_000_000, 1_700_000_000 + n_incidents * 180, 180)
    locations = [f"LOC-{rng.integers(1, 35):02d}" for _ in range(n_incidents)]

    # Latent physical disruption severity factors
    event_count = rng.poisson(lam=2.4, size=n_incidents) + 1
    log_volume = rng.gamma(shape=2.2, scale=18.0, size=n_incidents)
    max_log_feature_severity = rng.choice([1, 2, 3, 4], size=n_incidents, p=[0.42, 0.30, 0.18, 0.10])
    resource_diversity = rng.integers(1, 5, size=n_incidents)
    outage_duration_min = rng.exponential(scale=14.0, size=n_incidents)
    is_core_resource = rng.choice([0, 1], size=n_incidents, p=[0.72, 0.28])

    risk_logit = (
        0.52 * max_log_feature_severity
        + 0.032 * log_volume
        + 0.24 * event_count
        + 0.35 * resource_diversity
        + 0.04 * outage_duration_min
        + 0.85 * is_core_resource
        - 3.4
        + rng.normal(0.0, 0.45, size=n_incidents)
    )
    severity = np.where(risk_logit < 0.0, 0, np.where(risk_logit < 1.35, 1, 2))

    severity_df = pd.DataFrame(
        {
            "id": ids,
            "location": locations,
            "event_ts": timestamps,
            "fault_severity": severity,
        }
    )
    event_type_df = pd.DataFrame(
        {
            "id": ids,
            "event_count": event_count,
            "has_bgp_reset": (is_core_resource & (rng.random(n_incidents) > 0.35)).astype(int),
        }
    )
    log_feature_df = pd.DataFrame(
        {
            "id": ids,
            "log_volume": np.round(log_volume, 2),
            "log_feature_tier": max_log_feature_severity,
            "outage_duration_min": np.round(outage_duration_min, 2),
        }
    )
    resource_type_df = pd.DataFrame(
        {
            "id": ids,
            "resource_diversity": resource_diversity,
            "is_core_resource": is_core_resource,
        }
    )
    return {
        "severity_type": severity_df,
        "event_type": event_type_df,
        "log_feature": log_feature_df,
        "resource_type": resource_type_df,
    }


def join_and_engineer_features(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """Join multi-table disruption schema chronologically without future/location target leakage."""
    df = (
        tables["severity_type"]
        .merge(tables["event_type"], on="id")
        .merge(tables["log_feature"], on="id")
        .merge(tables["resource_type"], on="id")
        .sort_values("event_ts")
        .reset_index(drop=True)
    )
    # Causal rolling location incident count (strictly preceding rows only, zero leakage)
    df["location_recent_incidents"] = (
        df.groupby("location").cumcount().astype(float)
    )
    df["log_vol_per_event"] = df["log_volume"] / np.maximum(df["event_count"], 1)
    feature_cols = [
        "event_count",
        "has_bgp_reset",
        "log_volume",
        "log_feature_tier",
        "outage_duration_min",
        "resource_diversity",
        "is_core_resource",
        "location_recent_incidents",
        "log_vol_per_event",
    ]
    return df, feature_cols


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def _expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


class SeverityScoringEngine:
    """Native XGBoost Booster fault-severity model with Optuna HPO, temperature calibration, and TreeSHAP."""

    def __init__(self) -> None:
        self.model: xgb.Booster | None = None
        self.feature_cols: list[str] = []
        self.temperature: float = 1.0

    def train(self, df: pd.DataFrame, feature_cols: list[str], n_trials: int = 12) -> dict[str, Any]:
        """Train using chronological 65/15/20 train/val/test split to prevent temporal leakage."""
        self.feature_cols = list(feature_cols)
        n = len(df)
        tr_end = int(0.65 * n)
        va_end = int(0.80 * n)

        x_tr = df.iloc[:tr_end][feature_cols].to_numpy(dtype=np.float32)
        y_tr = df.iloc[:tr_end]["fault_severity"].to_numpy(dtype=int)
        x_va = df.iloc[tr_end:va_end][feature_cols].to_numpy(dtype=np.float32)
        y_va = df.iloc[tr_end:va_end]["fault_severity"].to_numpy(dtype=int)
        x_te = df.iloc[va_end:][feature_cols].to_numpy(dtype=np.float32)
        y_te = df.iloc[va_end:]["fault_severity"].to_numpy(dtype=int)

        class_counts = np.bincount(y_tr, minlength=3)
        class_weights = len(y_tr) / (3.0 * np.maximum(class_counts, 1))
        sample_weights = class_weights[y_tr]

        dtrain = xgb.DMatrix(x_tr, label=y_tr, weight=sample_weights, feature_names=feature_cols)
        dval = xgb.DMatrix(x_va, label=y_va, feature_names=feature_cols)
        dtest = xgb.DMatrix(x_te, label=y_te, feature_names=feature_cols)

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial: optuna.Trial) -> float:
            rounds = trial.suggest_int("n_estimators", 50, 140)
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "objective": "multi:softprob",
                "num_class": 3,
                "eval_metric": "mlogloss",
                "seed": 42,
                "nthread": 2,
            }
            bst = xgb.train(params, dtrain, num_boost_round=rounds, verbose_eval=False)
            va_probs = bst.predict(dval)
            preds = np.argmax(va_probs, axis=1)
            return _macro_f1(y_va, preds)

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)

        best_params = dict(study.best_params)
        best_rounds = int(best_params.pop("n_estimators"))
        train_params = {
            **best_params,
            "objective": "multi:softprob",
            "num_class": 3,
            "eval_metric": "mlogloss",
            "seed": 42,
            "nthread": 2,
        }
        self.model = xgb.train(train_params, dtrain, num_boost_round=best_rounds, verbose_eval=False)

        va_raw_probs = np.clip(self.model.predict(dval), 1e-6, 1.0 - 1e-6)
        va_logits = np.log(va_raw_probs)

        def nll_loss(t_arr: np.ndarray) -> float:
            t = max(0.2, float(t_arr[0]))
            scaled = va_logits / t
            scaled -= np.max(scaled, axis=1, keepdims=True)
            exps = np.exp(scaled)
            probs = exps / np.sum(exps, axis=1, keepdims=True)
            return float(-np.mean(np.log(np.clip(probs[np.arange(len(y_va)), y_va], 1e-9, 1.0))))

        res = minimize(nll_loss, x0=np.array([1.0]), bounds=[(0.25, 4.0)], method="L-BFGS-B")
        self.temperature = round(float(res.x[0]), 4)

        te_raw_probs = self.model.predict(dtest)
        te_cal_probs = self._apply_temperature(te_raw_probs)
        te_preds = np.argmax(te_cal_probs, axis=1)

        global_shap = self.compute_global_shap(x_te)

        return {
            "split_sizes": {"train": len(x_tr), "val": len(x_va), "test": len(x_te)},
            "best_params": {**best_params, "n_estimators": best_rounds},
            "calibration_temperature": self.temperature,
            "test_accuracy": round(float(np.mean(te_preds == y_te)), 4),
            "test_macro_f1": round(_macro_f1(y_te, te_preds), 4),
            "uncalibrated_ece": round(_expected_calibration_error(te_raw_probs, y_te), 4),
            "calibrated_ece": round(_expected_calibration_error(te_cal_probs, y_te), 4),
            "global_shap_importance": global_shap,
        }

    def _apply_temperature(self, raw_probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped) / max(0.2, self.temperature)
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def _raw_shap_contribs(self, x: np.ndarray) -> np.ndarray:
        """Compute exact TreeSHAP values via native XGBoost C++ pred_contribs."""
        assert self.model is not None
        dmat = xgb.DMatrix(x, feature_names=self.feature_cols)
        return self.model.predict(dmat, pred_contribs=True)

    def compute_global_shap(self, x: np.ndarray) -> dict[str, float]:
        contribs = self._raw_shap_contribs(x)
        feat_contribs = contribs[:, :, :-1] if contribs.ndim == 3 else contribs[:, :-1]
        mean_abs = np.mean(np.abs(feat_contribs), axis=(0, 1) if contribs.ndim == 3 else 0)
        ranked = sorted(
            zip(self.feature_cols, mean_abs, strict=True),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return {name: round(float(val), 4) for name, val in ranked}

    def explain_instance(self, row: dict[str, Any]) -> dict[str, Any]:
        """Score single disruption incident and return calibrated probabilities + top TreeSHAP drivers."""
        assert self.model is not None
        x = np.array([[float(row[c]) for c in self.feature_cols]], dtype=np.float32)
        dmat = xgb.DMatrix(x, feature_names=self.feature_cols)
        probs = self._apply_temperature(self.model.predict(dmat))[0]
        pred_cls = int(np.argmax(probs))

        contribs = self._raw_shap_contribs(x)
        cls_shap = contribs[0, pred_cls, :-1] if contribs.ndim == 3 else contribs[0, :-1]
        drivers = sorted(
            [
                {
                    "feature": col,
                    "value": round(float(row[col]), 3),
                    "shap_contribution": round(float(val), 4),
                }
                for col, val in zip(self.feature_cols, cls_shap, strict=True)
            ],
            key=lambda d: abs(d["shap_contribution"]),
            reverse=True,
        )
        return {
            "predicted_severity": pred_cls,
            "severity_label": SEVERITY_LABELS[pred_cls],
            "calibrated_probabilities": {
                SEVERITY_LABELS[idx]: round(float(probs[idx]), 4) for idx in range(3)
            },
            "top_shap_drivers": drivers[:5],
        }

    def save(self, out_dir: Path) -> None:
        assert self.model is not None
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(out_dir / "xgb_severity.json"))
        (out_dir / "severity_meta.json").write_text(
            json.dumps({"feature_cols": self.feature_cols, "temperature": self.temperature}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, out_dir: Path) -> "SeverityScoringEngine":
        meta = json.loads((out_dir / "severity_meta.json").read_text(encoding="utf-8"))
        inst = cls()
        inst.feature_cols = meta["feature_cols"]
        inst.temperature = float(meta["temperature"])
        model = xgb.Booster()
        model.load_model(str(out_dir / "xgb_severity.json"))
        inst.model = model
        return inst
