"""Generate synthetic network telemetry stream (with late/duplicate events & injected faults) and syslogs."""

import json
from pathlib import Path
import random
from configs.settings import get_settings


DEVICE_ROLES = {
    "CORE-RTR-01": ("core_router", "DC-NORTH"),
    "CORE-RTR-02": ("core_router", "DC-SOUTH"),
    "AGG-SW-01": ("agg_switch", "DC-NORTH"),
    "AGG-SW-02": ("agg_switch", "DC-NORTH"),
    "AGG-SW-03": ("agg_switch", "DC-SOUTH"),
    "EDGE-GW-01": ("edge_gateway", "POP-EAST"),
    "EDGE-GW-02": ("edge_gateway", "POP-WEST"),
    "EDGE-GW-03": ("edge_gateway", "POP-SOUTH"),
    "EDGE-GW-04": ("edge_gateway", "POP-CENTRAL"),
}


def generate_stream(data_dir: Path, n_minutes: int = 120, seed: int = 42) -> dict[str, int]:
    """Generate 120 minutes of 30s telemetry ticks with injected faults, late arrivals, and duplicates."""
    rng = random.Random(seed)
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    base_ts = 1_734_000_000
    events: list[dict] = []
    syslogs: list[dict] = []
    ev_seq = 0
    log_seq = 0

    # Inject two realistic cascading fault episodes:
    # Episode 1: minutes 45..52 on CORE-RTR-01 propagating downstream to AGG-SW-01, AGG-SW-02, EDGE-GW-01, EDGE-GW-02
    # Episode 2: minutes 85..92 on AGG-SW-03 propagating to EDGE-GW-03
    for step in range(n_minutes * 2):  # 30-second intervals
        ts = base_ts + step * 30
        minute = step // 2

        for dev_id, (role, site) in DEVICE_ROLES.items():
            ev_seq += 1
            base_lat = {"core_router": 8.0, "agg_switch": 14.0, "edge_gateway": 22.0}[role]
            lat = max(2.0, base_lat + rng.gauss(0.0, 2.0))
            loss = max(0.0, rng.gauss(0.05, 0.03))
            errs = rng.choices([0, 1], weights=[0.95, 0.05])[0]
            cpu = min(98.0, max(10.0, 32.0 + rng.gauss(0.0, 6.0)))
            util = min(98.0, max(15.0, 42.0 + rng.gauss(0.0, 8.0)))
            fault = False
            fault_label = "normal"

            # Episode 1 cascading fault
            if 45 <= minute <= 52 and dev_id in {"CORE-RTR-01", "AGG-SW-01", "AGG-SW-02", "EDGE-GW-01", "EDGE-GW-02"}:
                fault = True
                fault_label = "core_bgp_flap"
                if dev_id == "CORE-RTR-01":
                    lat += rng.uniform(75.0, 120.0)
                    loss += rng.uniform(4.5, 9.5)
                    errs += rng.randint(18, 40)
                    cpu += 38.0
                    util += 28.0
                    if step % 2 == 0:
                        log_seq += 1
                        syslogs.append(
                            {
                                "log_id": f"LOG-{log_seq:05d}",
                                "device_id": dev_id,
                                "event_ts_epoch": ts,
                                "facility": "BGP",
                                "severity": "CRITICAL",
                                "message": "BGP neighbor 10.12.0.2 hold timer expired; optical CRC errors spiked on xe-0/0/1.",
                            }
                        )
                else:
                    lat += rng.uniform(55.0, 95.0)
                    loss += rng.uniform(2.5, 6.0)
                    errs += rng.randint(5, 16)
                    util += 22.0
                    if step % 3 == 0:
                        log_seq += 1
                        syslogs.append(
                            {
                                "log_id": f"LOG-{log_seq:05d}",
                                "device_id": dev_id,
                                "event_ts_epoch": ts,
                                "facility": "QOS",
                                "severity": "ERROR",
                                "message": "Egress queue tail-drop congestion detected following upstream route churn.",
                            }
                        )

            # Episode 2 agg switch fault
            if 85 <= minute <= 92 and dev_id in {"AGG-SW-03", "EDGE-GW-03"}:
                fault = True
                fault_label = "agg_congestion_burst"
                lat += rng.uniform(65.0, 110.0)
                loss += rng.uniform(2.2, 5.2)
                errs += rng.randint(10, 24)
                cpu += 29.0
                util += 35.0
                if step % 2 == 0:
                    log_seq += 1
                    syslogs.append(
                        {
                            "log_id": f"LOG-{log_seq:05d}",
                            "device_id": dev_id,
                            "event_ts_epoch": ts,
                            "facility": "IFM",
                            "severity": "ERROR",
                            "message": "Interface Gi0/1 egress queue saturation and FCS frame errors.",
                        }
                    )

            # Simulate occasional acceptable late arrival (30-60s) and duplicate message delivery
            ingest_lag = 45 if ev_seq % 25 == 0 else 2
            rec = {
                "event_id": f"EVT-{ev_seq:06d}",
                "device_id": dev_id,
                "device_role": role,
                "site_id": site,
                "event_ts_epoch": ts,
                "ingest_ts_epoch": ts + ingest_lag,
                "latency_ms": round(lat, 3),
                "packet_loss_pct": round(min(100.0, loss), 3),
                "interface_errors": errs,
                "cpu_pct": round(min(100.0, cpu), 2),
                "utilization_pct": round(min(100.0, util), 2),
                "is_fault_injected": fault,
                "fault_label": fault_label,
            }
            events.append(rec)
            if ev_seq % 40 == 0:
                events.append(dict(rec))  # duplicate delivery to test dedup

    # Inject 5 out-of-order late events within allowed_lateness (90s behind watermark)
    late_base = base_ts + n_minutes * 60 - 90
    for k in range(5):
        events.append(
            {
                "event_id": f"LATE-OK-{k+1:03d}",
                "device_id": "CORE-RTR-01",
                "device_role": "core_router",
                "site_id": "DC-NORTH",
                "event_ts_epoch": late_base,
                "ingest_ts_epoch": late_base + 95,
                "latency_ms": 9.5,
                "packet_loss_pct": 0.05,
                "interface_errors": 0,
                "cpu_pct": 28.0,
                "utilization_pct": 41.0,
                "is_fault_injected": False,
                "fault_label": "normal",
            }
        )

    # Add malformed & excessively stale records beyond allowed_lateness
    events.append({"event_id": "BAD-001", "device_id": "CORE-RTR-01", "latency_ms": -5.0})
    events.append(
        {
            "event_id": "STALE-001",
            "device_id": "CORE-RTR-01",
            "device_role": "core_router",
            "site_id": "DC-NORTH",
            "event_ts_epoch": base_ts,
            "ingest_ts_epoch": base_ts + n_minutes * 60 + 400,
            "latency_ms": 9.0,
            "packet_loss_pct": 0.1,
            "interface_errors": 0,
            "cpu_pct": 25.0,
            "utilization_pct": 30.0,
        }
    )

    telem_path = raw_dir / "telemetry_stream.jsonl"
    syslog_path = raw_dir / "syslog_stream.jsonl"
    telem_path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    syslog_path.write_text("\n".join(json.dumps(s) for s in syslogs) + "\n", encoding="utf-8")
    return {"telemetry_records": len(events), "syslog_records": len(syslogs)}


if __name__ == "__main__":
    s = get_settings()
    print(generate_stream(s.data_dir))
