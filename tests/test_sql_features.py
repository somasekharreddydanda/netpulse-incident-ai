"""Tests for DuckDB BigQuery-compatible CTE, EWMA & robust MAD Z-score feature SQL."""

from pathlib import Path
from configs.settings import PROJECT_ROOT
from netpulse.warehouse.duckdb_executor import DuckDBTelemetryWarehouse


def test_duckdb_feature_engineering_sql(tmp_path: Path) -> None:
    wh = DuckDBTelemetryWarehouse(db_path=tmp_path / "test.duckdb", sql_dir=PROJECT_ROOT / "sql")
    rows = []
    base = 1_734_000_000
    for i in range(15):
        rows.append(
            {
                "window_start_epoch": base + i * 60,
                "event_date": "2026-12-13",
                "device_id": "CORE-RTR-01",
                "device_role": "core_router",
                "site_id": "DC-NORTH",
                "sample_count": 2,
                "avg_latency_ms": 100.0 if i == 14 else 10.0 + (i % 2),
                "max_latency_ms": 110.0 if i == 14 else 12.0,
                "avg_packet_loss_pct": 4.5 if i == 14 else 0.05,
                "sum_interface_errors": 22 if i == 14 else 0,
                "avg_cpu_pct": 70.0 if i == 14 else 30.0,
                "avg_utilization_pct": 85.0 if i == 14 else 40.0,
                "fault_flag": 1 if i == 14 else 0,
            }
        )
    assert wh.load_windowed_telemetry(rows) == 15
    feat_df = wh.compute_feature_table()
    assert len(feat_df) == 15
    assert "robust_z_latency" in feat_df.columns
    assert "ewma_latency_ms" in feat_df.columns
    # Last spike row must have large positive robust Z-score
    assert float(feat_df.iloc[-1]["robust_z_latency"]) > 5.0
