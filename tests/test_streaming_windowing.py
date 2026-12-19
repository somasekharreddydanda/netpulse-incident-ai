"""Tests for event-time windowing, deduplication, schema quarantine, and late-event handling."""

from netpulse.streaming.beam_pipeline import EventTimeWindowProcessor


def test_event_time_dedup_quarantine_and_lateness() -> None:
    proc = EventTimeWindowProcessor(window_sec=60, allowed_lateness_sec=120)
    base = 1_734_000_000
    events = [
        # Valid event
        {
            "event_id": "E1", "device_id": "CORE-RTR-01", "device_role": "core_router",
            "site_id": "DC-NORTH", "event_ts_epoch": base, "ingest_ts_epoch": base + 2,
            "latency_ms": 10.0, "packet_loss_pct": 0.1, "interface_errors": 0, "cpu_pct": 25.0, "utilization_pct": 40.0,
        },
        # Exact duplicate of E1
        {
            "event_id": "E1", "device_id": "CORE-RTR-01", "device_role": "core_router",
            "site_id": "DC-NORTH", "event_ts_epoch": base, "ingest_ts_epoch": base + 3,
            "latency_ms": 10.0, "packet_loss_pct": 0.1, "interface_errors": 0, "cpu_pct": 25.0, "utilization_pct": 40.0,
        },
        # Advances watermark to base + 300
        {
            "event_id": "E2", "device_id": "CORE-RTR-01", "device_role": "core_router",
            "site_id": "DC-NORTH", "event_ts_epoch": base + 300, "ingest_ts_epoch": base + 302,
            "latency_ms": 12.0, "packet_loss_pct": 0.0, "interface_errors": 0, "cpu_pct": 28.0, "utilization_pct": 42.0,
        },
        # Acceptable late event (within 120s of watermark)
        {
            "event_id": "E3", "device_id": "CORE-RTR-01", "device_role": "core_router",
            "site_id": "DC-NORTH", "event_ts_epoch": base + 240, "ingest_ts_epoch": base + 305,
            "latency_ms": 14.0, "packet_loss_pct": 0.2, "interface_errors": 1, "cpu_pct": 30.0, "utilization_pct": 45.0,
        },
        # Beyond allowed lateness -> dropped
        {
            "event_id": "E_LATE", "device_id": "CORE-RTR-01", "device_role": "core_router",
            "site_id": "DC-NORTH", "event_ts_epoch": base + 10, "ingest_ts_epoch": base + 310,
            "latency_ms": 15.0, "packet_loss_pct": 0.0, "interface_errors": 0, "cpu_pct": 25.0, "utilization_pct": 30.0,
        },
        # Invalid schema (negative latency) -> quarantined
        {"event_id": "E_BAD", "device_id": "CORE-RTR-01", "latency_ms": -4.0},
    ]

    windows, stats = proc.process_stream(events)
    assert stats.duplicates_dropped == 1
    assert stats.schema_quarantined == 1
    assert stats.late_dropped == 1
    assert stats.late_accepted == 1
    assert stats.valid_events == 3
    assert len(windows) == 3


def test_future_clock_skew_does_not_poison_watermark() -> None:
    proc = EventTimeWindowProcessor(window_sec=60, allowed_lateness_sec=120, max_future_skew_sec=1800)
    base = 1_734_000_000
    events = [
        {
            "event_id": "E1", "device_id": "CORE-RTR-01", "device_role": "core_router",
            "site_id": "DC-NORTH", "event_ts_epoch": base, "ingest_ts_epoch": base + 1,
            "latency_ms": 10.0, "packet_loss_pct": 0.0, "interface_errors": 0, "cpu_pct": 25.0, "utilization_pct": 40.0,
        },
        {
            "event_id": "E_FUTURE", "device_id": "CORE-RTR-01", "device_role": "core_router",
            "site_id": "DC-NORTH", "event_ts_epoch": base + 86_400, "ingest_ts_epoch": base + 2,
            "latency_ms": 12.0, "packet_loss_pct": 0.0, "interface_errors": 0, "cpu_pct": 25.0, "utilization_pct": 40.0,
        },
        {
            "event_id": "E2", "device_id": "CORE-RTR-01", "device_role": "core_router",
            "site_id": "DC-NORTH", "event_ts_epoch": base + 60, "ingest_ts_epoch": base + 62,
            "latency_ms": 11.0, "packet_loss_pct": 0.1, "interface_errors": 0, "cpu_pct": 26.0, "utilization_pct": 41.0,
        },
    ]
    windows, stats = proc.process_stream(events)
    assert stats.schema_quarantined == 1
    assert stats.late_dropped == 0
    assert stats.valid_events == 2
    assert len(windows) == 2
    assert stats.quarantine_records[0]["reason"] == "future_clock_skew"
