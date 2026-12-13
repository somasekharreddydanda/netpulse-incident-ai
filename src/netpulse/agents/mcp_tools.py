"""MCP tools and server for Network Telemetry, Syslog, Topology Blast Radius & HITL Remediation."""

from datetime import UTC, datetime
import json
from typing import Any
from uuid import uuid4
from mcp.server.mcpserver import MCPServer
from netpulse.correlation.topology_graph import NetworkTopologyCorrelator
from netpulse.warehouse.duckdb_executor import DuckDBTelemetryWarehouse


class NetworkRCAToolbox:
    """Provides typed, auditable operational tools for incident investigation and HITL remediation."""

    def __init__(
        self,
        warehouse: DuckDBTelemetryWarehouse,
        correlator: NetworkTopologyCorrelator,
    ) -> None:
        self.warehouse = warehouse
        self.correlator = correlator
        self.remediation_log: list[dict[str, Any]] = []

    def query_telemetry_window(self, device_id: str, limit: int = 10) -> dict[str, Any]:
        rows = self.warehouse.query_device_telemetry(device_id=device_id, limit=limit)
        return {"device_id": device_id, "window_count": len(rows), "windows": rows}

    def search_syslog_events(self, device_id: str, limit: int = 10) -> dict[str, Any]:
        logs = self.warehouse.query_syslogs(device_id=device_id, limit=limit)
        return {"device_id": device_id, "log_count": len(logs), "logs": logs}

    def analyze_topology_blast_radius(self, device_id: str) -> dict[str, Any]:
        return self.correlator.get_blast_radius(device_id=device_id)

    def execute_traffic_reroute(
        self,
        device_id: str,
        action: str,
        operator_id: str,
        approved: bool,
    ) -> dict[str, Any]:
        if not approved or not operator_id:
            return {"status": "rejected", "error": "Human operator approval required before rerouting core/agg traffic."}
        rec = {
            "remediation_id": f"REM-{uuid4().hex[:8].upper()}",
            "device_id": device_id,
            "action": action,
            "operator_id": operator_id,
            "status": "APPLIED_BGP_DRAIN",
            "executed_at": datetime.now(UTC).isoformat(),
        }
        self.remediation_log.append(rec)
        return rec


def create_netpulse_mcp_server(toolbox: NetworkRCAToolbox) -> MCPServer:
    """Create MCPServer exposing network telemetry, syslog, topology & remediation tools."""
    mcp = MCPServer(
        name="netpulse-rca-mcp",
        description="Network telemetry, syslog correlation, topology blast radius, and HITL remediation tools.",
    )

    @mcp.tool()
    def query_telemetry_window(device_id: str, limit: int = 10) -> dict[str, Any]:
        """Fetch recent windowed KPI telemetry for a network device from DuckDB/BigQuery."""
        return toolbox.query_telemetry_window(device_id=device_id, limit=limit)

    @mcp.tool()
    def search_syslog_events(device_id: str, limit: int = 10) -> dict[str, Any]:
        """Search recent syslog ERROR/CRITICAL events for a network device."""
        return toolbox.search_syslog_events(device_id=device_id, limit=limit)

    @mcp.tool()
    def analyze_topology_blast_radius(device_id: str) -> dict[str, Any]:
        """Compute downstream devices and affected services in the NetworkX topology graph."""
        return toolbox.analyze_topology_blast_radius(device_id=device_id)

    @mcp.tool()
    def execute_traffic_reroute(device_id: str, action: str, operator_id: str, approved: bool) -> dict[str, Any]:
        """Execute human-approved traffic drain/reroute remediation."""
        return toolbox.execute_traffic_reroute(device_id=device_id, action=action, operator_id=operator_id, approved=approved)

    return mcp
