"""Run streaming event-time processor + DuckDB/BigQuery feature pipeline + Topology Correlation."""

import json
from configs.settings import PROJECT_ROOT, get_settings
from netpulse.correlation.topology_graph import NetworkTopologyCorrelator
from netpulse.models.anomaly import StatisticalRobustZDetector
from netpulse.streaming.beam_pipeline import EventTimeWindowProcessor
from netpulse.warehouse.duckdb_executor import DuckDBTelemetryWarehouse


def run_pipeline() -> dict:
    settings = get_settings()
    raw_dir = settings.data_dir / "raw"
    if not (raw_dir / "telemetry_stream.jsonl").exists():
        from pipelines.generate_telemetry_stream import generate_stream

        generate_stream(settings.data_dir)

    raw_telem = [
        json.loads(line)
        for line in (raw_dir / "telemetry_stream.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    raw_logs = [
        json.loads(line)
        for line in (raw_dir / "syslog_stream.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    processor = EventTimeWindowProcessor(window_sec=60, allowed_lateness_sec=120)
    window_rows, stats = processor.process_stream(raw_telem)
    valid_logs = processor.validate_syslogs(raw_logs)

    wh = DuckDBTelemetryWarehouse(db_path=settings.duckdb_path, sql_dir=settings.sql_dir)
    wh.load_windowed_telemetry(window_rows)
    wh.load_syslogs(valid_logs)
    features_df = wh.compute_feature_table()

    # Run statistical anomaly screen + topology correlation
    stat_det = StatisticalRobustZDetector()
    feat_rows = features_df.to_dict(orient="records")
    preds = stat_det.predict(feat_rows)
    anomalies = [row for row, p in zip(feat_rows, preds, strict=True) if p == 1]

    correlator = NetworkTopologyCorrelator()
    incidents = correlator.correlate_alerts(anomalies)

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "streaming_stats": {
            "raw_events": stats.raw_events,
            "valid_events": stats.valid_events,
            "schema_quarantined": stats.schema_quarantined,
            "duplicates_dropped": stats.duplicates_dropped,
            "late_accepted": stats.late_accepted,
            "late_dropped": stats.late_dropped,
            "windows_emitted": stats.windows_emitted,
        },
        "feature_rows": len(features_df),
        "anomaly_windows_detected": len(anomalies),
        "correlated_incidents": [i.model_dump() for i in incidents[:10]],
    }
    (reports_dir / "streaming_and_correlation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
