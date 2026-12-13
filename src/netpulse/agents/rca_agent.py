"""LangGraph Root-Cause Investigation Agent with SQLite Checkpointing and HITL Remediation Gate."""

from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from netpulse.agents.mcp_tools import NetworkRCAToolbox
from netpulse.domain.models import RCARequest, RCAResponse, RemediationDecision


class RCAState(TypedDict, total=False):
    thread_id: str
    incident_id: str
    device_id: str
    telemetry: dict[str, Any]
    syslogs: dict[str, Any]
    blast_radius: dict[str, Any]
    ranked_hypotheses: list[dict[str, Any]]
    pending_remediation: dict[str, Any] | None
    remediation_result: dict[str, Any] | None
    status: str
    trace: list[str]


class NetworkRCAAgent:
    """Stateful LangGraph agent investigating network faults across telemetry, syslogs, and topology."""

    def __init__(self, toolbox: NetworkRCAToolbox, checkpoint_db_path: Path) -> None:
        self.toolbox = toolbox
        self.checkpoint_db_path = checkpoint_db_path
        self.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)

    def _build_graph(self, checkpointer: AsyncSqliteSaver):
        builder = StateGraph(RCAState)
        builder.add_node("gather_evidence", self._node_gather_evidence)
        builder.add_node("rank_hypotheses", self._node_rank_hypotheses)
        builder.add_node("hitl_remediation", self._node_hitl_remediation)

        builder.add_edge(START, "gather_evidence")
        builder.add_edge("gather_evidence", "rank_hypotheses")
        builder.add_conditional_edges(
            "rank_hypotheses",
            lambda s: "remediate" if s.get("pending_remediation") else "done",
            {"remediate": "hitl_remediation", "done": END},
        )
        builder.add_edge("hitl_remediation", END)
        return builder.compile(checkpointer=checkpointer)

    async def _node_gather_evidence(self, state: RCAState) -> dict[str, Any]:
        dev = state["device_id"]
        telem = self.toolbox.query_telemetry_window(dev, limit=12)
        logs = self.toolbox.search_syslog_events(dev, limit=12)
        blast = self.toolbox.analyze_topology_blast_radius(dev)
        trace = list(state.get("trace", []))
        trace.append(
            f"gather_evidence: device={dev}, windows={telem['window_count']}, "
            f"syslogs={logs['log_count']}, downstream={len(blast['downstream_devices'])}"
        )
        return {
            "telemetry": telem,
            "syslogs": logs,
            "blast_radius": blast,
            "trace": trace,
        }

    async def _node_rank_hypotheses(self, state: RCAState) -> dict[str, Any]:
        windows = state["telemetry"].get("windows", [])
        logs = state["syslogs"].get("logs", [])
        blast = state["blast_radius"]
        dev = state["device_id"]

        max_loss = max((float(w.get("avg_packet_loss_pct", 0.0)) for w in windows), default=0.0)
        max_lat = max((float(w.get("avg_latency_ms", 0.0)) for w in windows), default=0.0)
        total_errs = sum(int(w.get("sum_interface_errors", 0)) for w in windows)
        log_msgs = " ".join(str(l.get("message", "")) for l in logs).lower()

        hypotheses: list[dict[str, Any]] = []
        if "bgp" in log_msgs or max_loss >= 2.0:
            hypotheses.append(
                {
                    "rank": 1,
                    "root_cause": "Upstream BGP Peering Flap / Optical Link Degradation",
                    "confidence": 0.88 if "bgp" in log_msgs else 0.74,
                    "evidence": f"Peak packet loss {max_loss:.2f}%, {total_errs} interface CRC errors, syslog BGP/link alerts.",
                }
            )
        if max_lat >= 80.0 or "queue" in log_msgs or "congestion" in log_msgs:
            hypotheses.append(
                {
                    "rank": len(hypotheses) + 1,
                    "root_cause": "Egress Queue Congestion / Traffic Burst Saturation",
                    "confidence": 0.71,
                    "evidence": f"Peak latency {max_lat:.1f} ms across downstream path ({len(blast['affected_services'])} services exposed).",
                }
            )
        if not hypotheses:
            hypotheses.append(
                {
                    "rank": 1,
                    "root_cause": "Transient Edge Metric Jitter (Non-Critical)",
                    "confidence": 0.62,
                    "evidence": f"No severe BGP/CRC error bursts observed in recent {len(windows)} telemetry windows.",
                }
            )

        hypotheses.sort(key=lambda h: h["confidence"], reverse=True)
        for idx, h in enumerate(hypotheses, start=1):
            h["rank"] = idx

        needs_remediation = hypotheses[0]["confidence"] >= 0.72 and (max_loss >= 1.5 or max_lat >= 80.0)
        pending = (
            {
                "tool_name": "execute_traffic_reroute",
                "device_id": dev,
                "action": f"BGP graceful drain and reroute traffic around {dev}",
                "impacted_services": blast.get("affected_services", []),
            }
            if needs_remediation
            else None
        )

        trace = list(state.get("trace", []))
        trace.append(f"rank_hypotheses: top='{hypotheses[0]['root_cause']}' conf={hypotheses[0]['confidence']}")
        return {
            "ranked_hypotheses": hypotheses,
            "pending_remediation": pending,
            "status": "awaiting_approval" if pending else "completed",
            "trace": trace,
        }

    async def _node_hitl_remediation(self, state: RCAState) -> dict[str, Any]:
        pending = state["pending_remediation"]
        assert pending is not None
        raw = interrupt({"incident_id": state["incident_id"], "pending_remediation": pending})
        decision = RemediationDecision.model_validate(raw)

        result = self.toolbox.execute_traffic_reroute(
            device_id=pending["device_id"],
            action=pending["action"],
            operator_id=decision.operator_id,
            approved=decision.approved,
        )
        trace = list(state.get("trace", []))
        trace.append(f"hitl_remediation: approved={decision.approved} by {decision.operator_id}")
        return {
            "remediation_result": result,
            "pending_remediation": None,
            "status": "completed" if decision.approved else "rejected",
            "trace": trace,
        }

    async def investigate(self, req: RCARequest) -> RCAResponse:
        thread_id = req.thread_id or f"rca-{uuid4().hex[:8]}"
        incident_id = req.incident_id or f"INC-{uuid4().hex[:6].upper()}"
        init_state: RCAState = {
            "thread_id": thread_id,
            "incident_id": incident_id,
            "device_id": req.device_id,
            "trace": [f"start_rca: device={req.device_id}"],
        }
        config = {"configurable": {"thread_id": thread_id}}

        async with AsyncSqliteSaver.from_conn_string(str(self.checkpoint_db_path)) as saver:
            graph = self._build_graph(saver)
            result = await graph.ainvoke(init_state, config=config)
            snap = await graph.aget_state(config)

        return self._to_response(result, snap.next)

    async def resolve_remediation(self, thread_id: str, decision: RemediationDecision) -> RCAResponse:
        config = {"configurable": {"thread_id": thread_id}}
        async with AsyncSqliteSaver.from_conn_string(str(self.checkpoint_db_path)) as saver:
            graph = self._build_graph(saver)
            snap = await graph.aget_state(config)
            if not snap.values:
                raise KeyError(f"Unknown RCA thread_id '{thread_id}'")
            result = await graph.ainvoke(Command(resume=decision.model_dump()), config=config)
            snap_after = await graph.aget_state(config)

        return self._to_response(result, snap_after.next)

    @staticmethod
    def _to_response(state: dict[str, Any], next_nodes: tuple[str, ...]) -> RCAResponse:
        pending = state.get("pending_remediation")
        status = "awaiting_approval" if (next_nodes and pending is not None) else state.get("status", "completed")
        blast = state.get("blast_radius", {})
        return RCAResponse(
            thread_id=state["thread_id"],
            incident_id=state["incident_id"],
            status=status,
            root_candidate_device=state["device_id"],
            blast_radius_devices=blast.get("downstream_devices", []),
            ranked_hypotheses=state.get("ranked_hypotheses", []),
            supporting_evidence={
                "telemetry_windows": state.get("telemetry", {}).get("windows", [])[:5],
                "syslogs": state.get("syslogs", {}).get("logs", [])[:5],
                "affected_services": blast.get("affected_services", []),
            },
            pending_remediation=pending,
            remediation_result=state.get("remediation_result"),
            trace=state.get("trace", []),
        )
