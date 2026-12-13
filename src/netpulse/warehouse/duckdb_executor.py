"""DuckDB local SQL execution engine mirroring BigQuery DDL & window feature transforms."""

from pathlib import Path
import duckdb
import pandas as pd
from netpulse.domain.models import SyslogEvent


class DuckDBTelemetryWarehouse:
    """Executes GoogleSQL/ANSI analytical CTEs & window features locally on DuckDB."""

    def __init__(self, db_path: Path, sql_dir: Path) -> None:
        self.db_path = db_path
        self.sql_dir = sql_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path))

    def _init_tables(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_windowed (
                    window_start_epoch BIGINT,
                    event_date DATE,
                    device_id VARCHAR,
                    device_role VARCHAR,
                    site_id VARCHAR,
                    sample_count INTEGER,
                    avg_latency_ms DOUBLE,
                    max_latency_ms DOUBLE,
                    avg_packet_loss_pct DOUBLE,
                    sum_interface_errors INTEGER,
                    avg_cpu_pct DOUBLE,
                    avg_utilization_pct DOUBLE,
                    fault_flag INTEGER
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS syslog_events (
                    log_id VARCHAR PRIMARY KEY,
                    device_id VARCHAR,
                    event_ts_epoch BIGINT,
                    facility VARCHAR,
                    severity VARCHAR,
                    message VARCHAR
                );
                """
            )

    def load_windowed_telemetry(self, rows: list[dict]) -> int:
        """Replace telemetry_windowed table with freshly processed streaming windows."""
        df = pd.DataFrame(rows)
        with self._connect() as conn:
            conn.execute("DELETE FROM telemetry_windowed")
            if not df.empty:
                conn.register("tmp_telemetry_df", df)
                conn.execute(
                    """
                    INSERT INTO telemetry_windowed
                    SELECT
                        CAST(window_start_epoch AS BIGINT),
                        CAST(event_date AS DATE),
                        device_id, device_role, site_id,
                        CAST(sample_count AS INTEGER),
                        CAST(avg_latency_ms AS DOUBLE),
                        CAST(max_latency_ms AS DOUBLE),
                        CAST(avg_packet_loss_pct AS DOUBLE),
                        CAST(sum_interface_errors AS INTEGER),
                        CAST(avg_cpu_pct AS DOUBLE),
                        CAST(avg_utilization_pct AS DOUBLE),
                        CAST(fault_flag AS INTEGER)
                    FROM tmp_telemetry_df
                    """
                )
        return len(rows)

    def load_syslogs(self, logs: list[SyslogEvent]) -> int:
        """Load deduplicated syslog records into DuckDB."""
        df = pd.DataFrame([l.model_dump() for l in logs])
        with self._connect() as conn:
            conn.execute("DELETE FROM syslog_events")
            if not df.empty:
                conn.register("tmp_syslog_df", df)
                conn.execute("INSERT INTO syslog_events SELECT * FROM tmp_syslog_df")
        return len(logs)

    def compute_feature_table(self) -> pd.DataFrame:
        """Run sql/bigquery/feature_engineering.sql directly via DuckDB."""
        sql_file = self.sql_dir / "bigquery" / "feature_engineering.sql"
        raw_sql = sql_file.read_text(encoding="utf-8")
        with self._connect() as conn:
            return conn.execute(raw_sql).df()

    def query_device_telemetry(self, device_id: str, limit: int = 20) -> list[dict]:
        """Query recent telemetry windows for a target network device."""
        with self._connect() as conn:
            df = conn.execute(
                """
                SELECT window_start_epoch, device_id, device_role, avg_latency_ms,
                       avg_packet_loss_pct, sum_interface_errors, avg_cpu_pct, avg_utilization_pct, fault_flag
                FROM telemetry_windowed
                WHERE device_id = ?
                ORDER BY window_start_epoch DESC
                LIMIT ?
                """,
                [device_id, limit],
            ).df()
        return df.to_dict(orient="records")

    def query_syslogs(self, device_id: str, limit: int = 15) -> list[dict]:
        """Fetch recent syslog errors/warnings for a target device."""
        with self._connect() as conn:
            df = conn.execute(
                """
                SELECT log_id, device_id, event_ts_epoch, facility, severity, message
                FROM syslog_events
                WHERE device_id = ?
                ORDER BY event_ts_epoch DESC
                LIMIT ?
                """,
                [device_id, limit],
            ).df()
        return df.to_dict(orient="records")
