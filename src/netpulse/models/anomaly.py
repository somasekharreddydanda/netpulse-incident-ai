"""Multi-paradigm anomaly detection: Robust Statistical Z-Score, Pure-NumPy Isolation Forest & PyTorch Autoencoder."""

from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn as nn


def _c_factor(n: int) -> float:
    """Average path length of unsuccessful search in BST for Isolation Forest normalization."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)


@dataclass
class _IsoNode:
    split_feat: int = -1
    split_val: float = 0.0
    left: "_IsoNode | None" = None
    right: "_IsoNode | None" = None
    size: int = 0


class IsolationTreeEnsemble:
    """Pure-NumPy Isolation Forest anomaly detector with exact path-length normalization."""

    def __init__(self, n_trees: int = 80, sample_size: int = 256, contamination: float = 0.08, seed: int = 42) -> None:
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.contamination = contamination
        self.seed = seed
        self.trees: list[_IsoNode] = []
        self.max_depth = 8
        self.threshold_ = 0.55
        self._c_sample = 1.0

    def _build_tree(self, x: np.ndarray, depth: int, rng: np.random.Generator) -> _IsoNode:
        n_rows, n_cols = x.shape
        if depth >= self.max_depth or n_rows <= 1:
            return _IsoNode(size=n_rows)

        feat_order = rng.permutation(n_cols)
        for feat in feat_order:
            col = x[:, feat]
            lo, hi = float(col.min()), float(col.max())
            if hi > lo:
                split_val = float(rng.uniform(lo, hi))
                mask = col < split_val
                return _IsoNode(
                    split_feat=int(feat),
                    split_val=split_val,
                    left=self._build_tree(x[mask], depth + 1, rng),
                    right=self._build_tree(x[~mask], depth + 1, rng),
                    size=n_rows,
                )
        return _IsoNode(size=n_rows)

    def _path_len(self, row: np.ndarray, node: _IsoNode, depth: int) -> float:
        if node.split_feat == -1 or node.left is None or node.right is None:
            return float(depth) + _c_factor(node.size)
        if row[node.split_feat] < node.split_val:
            return self._path_len(row, node.left, depth + 1)
        return self._path_len(row, node.right, depth + 1)

    def fit(self, x_train: np.ndarray) -> "IsolationTreeEnsemble":
        rng = np.random.default_rng(self.seed)
        n = x_train.shape[0]
        sub_n = min(self.sample_size, n)
        self.max_depth = max(4, int(math.ceil(math.log2(max(2, sub_n)))))
        self._c_sample = max(1e-6, _c_factor(sub_n))
        self.trees = []
        for _ in range(self.n_trees):
            idx = rng.choice(n, size=sub_n, replace=False)
            self.trees.append(self._build_tree(x_train[idx], 0, rng))

        scores = self.score_samples(x_train)
        self.threshold_ = float(np.quantile(scores, 1.0 - self.contamination))
        return self

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        """Return anomaly score in (0, 1]; values closer to 1 indicate strong anomalies."""
        scores = np.zeros((x.shape[0],), dtype=np.float64)
        for i in range(x.shape[0]):
            avg_depth = sum(self._path_len(x[i], tree, 0) for tree in self.trees) / len(self.trees)
            scores[i] = 2.0 ** (-avg_depth / self._c_sample)
        return scores

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.score_samples(x) >= self.threshold_).astype(int)


class _AutoencoderNet(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 4),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class PyTorchAutoencoderDetector:
    """Deep reconstruction-error anomaly detector trained on normal network telemetry."""

    def __init__(self, in_dim: int, contamination: float = 0.08, seed: int = 42) -> None:
        torch.manual_seed(seed)
        self.in_dim = in_dim
        self.contamination = contamination
        self.net = _AutoencoderNet(in_dim)
        self.mean_ = np.zeros((1, in_dim), dtype=np.float32)
        self.std_ = np.ones((1, in_dim), dtype=np.float32)
        self.threshold_ = 1.0

    def fit(self, x_normal: np.ndarray, epochs: int = 35, lr: float = 5e-3) -> "PyTorchAutoencoderDetector":
        self.mean_ = x_normal.mean(axis=0, keepdims=True).astype(np.float32)
        self.std_ = np.maximum(x_normal.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        scaled = (x_normal.astype(np.float32) - self.mean_) / self.std_

        x_t = torch.tensor(scaled, dtype=torch.float32)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        self.net.train()
        for _ in range(epochs):
            opt.zero_grad()
            recon = self.net(x_t)
            loss = loss_fn(recon, x_t)
            loss.backward()
            opt.step()

        errors = self.score_samples(x_normal)
        self.threshold_ = float(np.quantile(errors, 1.0 - self.contamination))
        return self

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        scaled = (x.astype(np.float32) - self.mean_) / self.std_
        x_t = torch.tensor(scaled, dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            recon = self.net(x_t)
            mse = torch.mean((recon - x_t) ** 2, dim=1).cpu().numpy()
        return mse

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.score_samples(x) >= self.threshold_).astype(int)


class StatisticalRobustZDetector:
    """Device-role-aware statistical threshold detector over robust MAD Z-score, loss & interface errors."""

    ROLE_Z_THRESHOLDS: dict[str, float] = {
        "core_router": 2.8,
        "agg_switch": 3.0,
        "edge_gateway": 3.2,
        "access_node": 3.5,
    }

    def predict(self, rows: list[dict]) -> np.ndarray:
        preds = []
        for row in rows:
            z_thresh = self.ROLE_Z_THRESHOLDS.get(str(row.get("device_role", "")), 3.0)
            is_anom = (
                abs(float(row.get("robust_z_latency", 0.0))) >= z_thresh
                or float(row.get("avg_packet_loss_pct", 0.0)) >= 1.8
                or int(row.get("sum_interface_errors", 0)) >= 15
            )
            preds.append(1 if is_anom else 0)
        return np.asarray(preds, dtype=int)
