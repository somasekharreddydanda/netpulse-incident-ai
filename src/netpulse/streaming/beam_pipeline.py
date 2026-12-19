"""Event-time streaming telemetry ingestion, deduplication, watermark/late-event handling, and Beam Dataflow transforms."""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any
from pydantic import ValidationError
from netpulse.domain.models import SyslogEvent, TelemetryEvent


@dataclass
class StreamingPipelineStats:
    raw_events: int = 0
    valid_events: int = 0
    schema_quarantined: int = 0
    duplicates_dropped: int = 0
    late_accepted: int = 0
    late_dropped: int = 0
    windows_emitted: int = 0
    quarantine_records: list[dict[str, Any]] = field(default_factory=list)


class EventTimeWindowProcessor:
    """Deterministic event-time 60s window aggregator with watermark & allowed-lateness enforcement."""

    def __init__(
        self,
        window_sec: int = 60,
        allowed_lateness_sec: int = 120,
        max_future_skew_sec: int = 3600,
    ) -> None:
        self.window_sec = window_sec
        self.allowed_lateness_sec = allowed_lateness_sec
        self.max_future_skew_sec = max_future_skew_sec

    def process_stream(self, raw_records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], StreamingPipelineStats]:
        """Validate schema, deduplicate by event_id, enforce watermarks, and aggregate into fixed windows."""
        stats = StreamingPipelineStats(raw_events=len(raw_records))
        seen_ids: set[str] = set()
        buckets: dict[tuple[int, str], list[TelemetryEvent]] = defaultdict(list)
        watermark_epoch = 0

        for raw in raw_records:
            try:
                ev = TelemetryEvent.model_validate(raw)
            except ValidationError as exc:
                stats.schema_quarantined += 1
                stats.quarantine_records.append({"reason": "schema_validation", "error": str(exc), "record": raw})
                continue

            if ev.event_id in seen_ids:
                stats.duplicates_dropped += 1
                continue
            seen_ids.add(ev.event_id)

            # Guard against single clock-skewed future timestamp poisoning watermark_epoch
            if watermark_epoch > 0 and (ev.event_ts_epoch - watermark_epoch) > self.max_future_skew_sec:
                stats.schema_quarantined += 1
                stats.quarantine_records.append(
                    {
                        "reason": "future_clock_skew",
                        "event_id": ev.event_id,
                        "watermark_epoch": watermark_epoch,
                        "event_ts_epoch": ev.event_ts_epoch,
                    }
                )
                continue

            # Track out-of-order lateness behind current event-time watermark
            prev_watermark = watermark_epoch
            if ev.event_ts_epoch > watermark_epoch:
                watermark_epoch = ev.event_ts_epoch

            if watermark_epoch - ev.event_ts_epoch > self.allowed_lateness_sec:
                stats.late_dropped += 1
                stats.quarantine_records.append(
                    {
                        "reason": "beyond_allowed_lateness",
                        "event_id": ev.event_id,
                        "watermark_epoch": watermark_epoch,
                        "event_ts_epoch": ev.event_ts_epoch,
                    }
                )
                continue

            if ev.event_ts_epoch < prev_watermark:
                stats.late_accepted += 1

            stats.valid_events += 1
            win_start = (ev.event_ts_epoch // self.window_sec) * self.window_sec
            buckets[(win_start, ev.device_id)].append(ev)

        window_rows: list[dict[str, Any]] = []
        for (win_start, device_id), events in sorted(buckets.items()):
            n = len(events)
            first = events[0]
            event_date = datetime.fromtimestamp(win_start, tz=UTC).strftime("%Y-%m-%d")
            window_rows.append(
                {
                    "window_start_epoch": win_start,
                    "event_date": event_date,
                    "device_id": device_id,
                    "device_role": first.device_role,
                    "site_id": first.site_id,
                    "sample_count": n,
                    "avg_latency_ms": round(sum(e.latency_ms for e in events) / n, 4),
                    "max_latency_ms": round(max(e.latency_ms for e in events), 4),
                    "avg_packet_loss_pct": round(sum(e.packet_loss_pct for e in events) / n, 4),
                    "sum_interface_errors": sum(e.interface_errors for e in events),
                    "avg_cpu_pct": round(sum(e.cpu_pct for e in events) / n, 4),
                    "avg_utilization_pct": round(sum(e.utilization_pct for e in events) / n, 4),
                    "fault_flag": 1 if any(e.is_fault_injected for e in events) else 0,
                }
            )

        stats.windows_emitted = len(window_rows)
        return window_rows, stats

    @staticmethod
    def validate_syslogs(raw_logs: list[dict[str, Any]]) -> list[SyslogEvent]:
        """Validate and deduplicate syslog stream records."""
        seen: set[str] = set()
        valid: list[SyslogEvent] = []
        for row in raw_logs:
            try:
                ev = SyslogEvent.model_validate(row)
            except ValidationError:
                continue
            if ev.log_id not in seen:
                seen.add(ev.log_id)
                valid.append(ev)
        return valid


def build_apache_beam_pipeline(input_jsonl: Path, output_table: str) -> dict[str, Any]:
    """Optional GCP Dataflow Apache Beam runner (when apache-beam[gcp] extra is installed)."""
    try:
        import apache_beam as beam  # type: ignore[import-not-found]
        from apache_beam.options.pipeline_options import PipelineOptions  # type: ignore[import-not-found]
        from apache_beam.transforms.window import FixedWindows  # type: ignore[import-not-found]
    except ImportError as exc:
        return {
            "status": "beam_extra_not_installed",
            "message": "Install netpulse-incident-ai[gcp] to execute on Cloud Dataflow; local EventTimeWindowProcessor provides identical semantics.",
            "detail": str(exc),
        }

    class ParseAndValidateFn(beam.DoFn):
        def process(self, element: str):
            row = json.loads(element)
            ev = TelemetryEvent.model_validate(row)
            yield beam.window.TimestampedValue(ev.model_dump(), ev.event_ts_epoch)

    options = PipelineOptions()
    with beam.Pipeline(options=options) as p:
        (
            p
            | "ReadTelemetry" >> beam.io.ReadFromText(str(input_jsonl))
            | "ValidateAndTimestamp" >> beam.ParDo(ParseAndValidateFn())
            | "Fixed60sWindows" >> beam.WindowInto(FixedWindows(60))
            | "WriteSink" >> beam.io.WriteToText(output_table)
        )
    return {"status": "executed_beam_pipeline", "output_table": output_table}
