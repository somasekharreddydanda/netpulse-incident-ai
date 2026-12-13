-- BigQuery Production DDL (Partitioned by event date, Clustered by device_id & device_role)
-- Executed directly on GCP BigQuery; mirrored locally in DuckDB via sql/duckdb_mirror.

CREATE SCHEMA IF NOT EXISTS netpulse_telemetry;

CREATE TABLE IF NOT EXISTS netpulse_telemetry.telemetry_windowed (
    window_start_epoch BIGINT NOT NULL,
    event_date DATE NOT NULL,
    device_id STRING NOT NULL,
    device_role STRING NOT NULL,
    site_id STRING NOT NULL,
    sample_count INT64 NOT NULL,
    avg_latency_ms FLOAT64 NOT NULL,
    max_latency_ms FLOAT64 NOT NULL,
    avg_packet_loss_pct FLOAT64 NOT NULL,
    sum_interface_errors INT64 NOT NULL,
    avg_cpu_pct FLOAT64 NOT NULL,
    avg_utilization_pct FLOAT64 NOT NULL,
    fault_flag INT64 NOT NULL
)
PARTITION BY event_date
CLUSTER BY device_id, device_role;

CREATE TABLE IF NOT EXISTS netpulse_telemetry.syslog_events (
    log_id STRING NOT NULL,
    device_id STRING NOT NULL,
    event_ts_epoch INT64 NOT NULL,
    event_date DATE NOT NULL,
    facility STRING NOT NULL,
    severity STRING NOT NULL,
    message STRING NOT NULL
)
PARTITION BY event_date
CLUSTER BY device_id, severity;
