"""Tests for NetworkX topology correlation and LangGraph + MCP HITL RCA agent."""

from pathlib import Path
import pytest
from configs.settings import PROJECT_ROOT
from netpulse.agents.mcp_tools import NetworkRCAToolbox, create_netpulse_mcp_server
from netpulse.agents.rca_agent import NetworkRCAAgent
from netpulse.correlation.topology_graph import NetworkTopologyCorrelator
from netpulse.domain.models import RCARequest, RemediationDecision, SyslogEvent
from netpulse.warehouse.duckdb_executor import DuckDBTelemetryWarehouse


def test_topology_correlator_identifies_upstream_root() -> None:
    correlator = NetworkTopologyCorrelator()
    alerts = [
        {"device_id": "CORE-RTR-01", "window_start_epoch": 1734000000},
        {"device_id": "AGG-SW-01", "window_start_epoch": 1734000060},
        {"device_id": "EDGE-GW-01", "window_start_epoch": 1734000060},
        {"device_id": "EDGE-GW-02", "window_start_epoch": 1734000120},
    ]
    incidents = correlator.correlate_alerts(alerts)
    assert len(incidents) == 1
    assert incidents[0].root_candidate_device == "CORE-RTR-01"
    assert "svc-payments-api" in incidents[0].affected_services


@pytest.mark.asyncio
async def test_rca_agent_hitl_and_mcp_tools(tmp_path: Path) -> None:
    wh = DuckDBTelemetryWarehouse(db_path=tmp_path / "net.duckdb", sql_dir=PROJECT_ROOT / "sql")
    wh.load_windowed_telemetry(
        [
            {
                "window_start_epoch": 1734000000, "event_date": "2026-12-13",
                "device_id": "CORE-RTR-01", "device_role": "core_router", "site_id": "DC-NORTH",
                "sample_count": 2, "avg_latency_ms": 115.0, "max_latency_ms": 130.0,
                "avg_packet_loss_pct": 6.2, "sum_interface_errors": 28, "avg_cpu_pct": 78.0,
                "avg_utilization_pct": 85.0, "fault_flag": 1,
            }
        ]
    )
    wh.load_syslogs(
        [
            SyslogEvent(
                log_id="L1", device_id="CORE-RTR-01", event_ts_epoch=1734000010,
                facility="BGP", severity="CRITICAL", message="BGP neighbor hold timer expired.",
            )
        ]
    )

    correlator = NetworkTopologyCorrelator()
    toolbox = NetworkRCAToolbox(warehouse=wh, correlator=correlator)
    mcp = create_netpulse_mcp_server(toolbox)
    tools = await mcp.list_tools()
    assert len(tools) == 4

    agent = NetworkRCAAgent(toolbox=toolbox, checkpoint_db_path=tmp_path / "ckpt.db")
    paused = await agent.investigate(RCARequest(device_id="CORE-RTR-01", thread_id="rca-test-1"))
    assert paused.status == "awaiting_approval"
    assert paused.pending_remediation is not None

    completed = await agent.resolve_remediation(
        "rca-test-1",
        RemediationDecision(approved=True, operator_id="noc-admin", comment="Drain approved"),
    )
    assert completed.status == "completed"
    assert completed.remediation_result["status"] == "APPLIED_BGP_DRAIN"
