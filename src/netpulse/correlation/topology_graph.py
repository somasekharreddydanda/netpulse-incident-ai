"""NetworkX topology-aware incident correlation and temporal alert grouping."""

from collections import defaultdict
import networkx as nx
from netpulse.domain.models import CorrelatedIncident


def build_reference_topology() -> nx.DiGraph:
    """Construct realistic hierarchical carrier network dependency topology."""
    g = nx.DiGraph()
    nodes = [
        ("CORE-RTR-01", {"role": "core_router", "site": "DC-NORTH", "tier": 1, "weight": 5.0}),
        ("CORE-RTR-02", {"role": "core_router", "site": "DC-SOUTH", "tier": 1, "weight": 5.0}),
        ("AGG-SW-01", {"role": "agg_switch", "site": "DC-NORTH", "tier": 2, "weight": 3.0}),
        ("AGG-SW-02", {"role": "agg_switch", "site": "DC-NORTH", "tier": 2, "weight": 3.0}),
        ("AGG-SW-03", {"role": "agg_switch", "site": "DC-SOUTH", "tier": 2, "weight": 3.0}),
        ("EDGE-GW-01", {"role": "edge_gateway", "site": "POP-EAST", "tier": 3, "weight": 1.8}),
        ("EDGE-GW-02", {"role": "edge_gateway", "site": "POP-WEST", "tier": 3, "weight": 1.8}),
        ("EDGE-GW-03", {"role": "edge_gateway", "site": "POP-SOUTH", "tier": 3, "weight": 1.8}),
        ("EDGE-GW-04", {"role": "edge_gateway", "site": "POP-CENTRAL", "tier": 3, "weight": 1.8}),
        ("svc-payments-api", {"role": "service", "site": "APP", "tier": 4, "weight": 4.0}),
        ("svc-voice-ims", {"role": "service", "site": "APP", "tier": 4, "weight": 3.5}),
        ("svc-cloud-ingress", {"role": "service", "site": "APP", "tier": 4, "weight": 3.0}),
        ("svc-enterprise-vpn", {"role": "service", "site": "APP", "tier": 4, "weight": 2.5}),
    ]
    g.add_nodes_from(nodes)

    edges = [
        ("CORE-RTR-01", "AGG-SW-01"),
        ("CORE-RTR-01", "AGG-SW-02"),
        ("CORE-RTR-02", "AGG-SW-03"),
        ("CORE-RTR-02", "AGG-SW-02"),  # redundant peering
        ("AGG-SW-01", "EDGE-GW-01"),
        ("AGG-SW-01", "EDGE-GW-02"),
        ("AGG-SW-02", "EDGE-GW-02"),
        ("AGG-SW-02", "EDGE-GW-04"),
        ("AGG-SW-03", "EDGE-GW-03"),
        ("EDGE-GW-01", "svc-payments-api"),
        ("EDGE-GW-02", "svc-payments-api"),
        ("EDGE-GW-02", "svc-cloud-ingress"),
        ("EDGE-GW-03", "svc-voice-ims"),
        ("EDGE-GW-04", "svc-enterprise-vpn"),
    ]
    g.add_edges_from(edges)
    return g


class NetworkTopologyCorrelator:
    """Clusters temporal anomalies along topology reachability paths into ranked incidents."""

    def __init__(self, graph: nx.DiGraph | None = None, temporal_bucket_sec: int = 300) -> None:
        self.graph = graph or build_reference_topology()
        self.temporal_bucket_sec = temporal_bucket_sec

    def get_blast_radius(self, device_id: str) -> dict:
        """Return downstream devices and customer-facing services impacted by device_id."""
        if device_id not in self.graph:
            return {"device_id": device_id, "downstream_devices": [], "affected_services": [], "upstream_dependencies": []}
        descendants = sorted(nx.descendants(self.graph, device_id))
        ancestors = sorted(nx.ancestors(self.graph, device_id))
        downstream_devices = [d for d in descendants if self.graph.nodes[d].get("role") != "service"]
        affected_services = [d for d in descendants if self.graph.nodes[d].get("role") == "service"]
        return {
            "device_id": device_id,
            "role": self.graph.nodes[device_id].get("role", "unknown"),
            "downstream_devices": downstream_devices,
            "affected_services": affected_services,
            "upstream_dependencies": ancestors,
        }

    def correlate_alerts(self, anomaly_events: list[dict]) -> list[CorrelatedIncident]:
        """Group concurrent alerts and identify top upstream root candidate per cluster."""
        if not anomaly_events:
            return []

        buckets: dict[int, list[dict]] = defaultdict(list)
        for ev in anomaly_events:
            bucket = (int(ev["window_start_epoch"]) // self.temporal_bucket_sec) * self.temporal_bucket_sec
            buckets[bucket].append(ev)

        incidents: list[CorrelatedIncident] = []
        inc_idx = 0
        for bucket_ts, events in sorted(buckets.items()):
            devices = sorted({str(e["device_id"]) for e in events})
            # Partition devices into connected components over undirected view of affected subgraph + ancestors
            sub_nodes = set(devices)
            for dev in devices:
                if dev in self.graph:
                    sub_nodes.update(nx.ancestors(self.graph, dev))
                    sub_nodes.update(nx.descendants(self.graph, dev))
            # Score candidate roots by how many alerting devices they cover + tier priority
            best_root = devices[0]
            best_score = -1.0
            for cand in sorted(sub_nodes):
                if cand not in self.graph or self.graph.nodes[cand].get("role") == "service":
                    continue
                reachable = {cand} | nx.descendants(self.graph, cand)
                covered = len(reachable & set(devices))
                if covered == 0:
                    continue
                in_alert_bonus = 1.5 if cand in devices else 0.0
                tier_weight = float(self.graph.nodes[cand].get("weight", 1.0))
                score = covered * 3.0 + in_alert_bonus + 0.4 * tier_weight
                if score > best_score:
                    best_score = score
                    best_root = cand

            blast = self.get_blast_radius(best_root)
            all_affected_devs = sorted(set(devices) | set(blast["downstream_devices"]))
            impact = round(
                len(all_affected_devs) * 1.5 + len(blast["affected_services"]) * 2.5 + 0.5 * len(events),
                2,
            )
            sev_label = "Critical" if impact >= 10.0 else ("Moderate" if impact >= 5.5 else "Minor")
            inc_idx += 1
            incidents.append(
                CorrelatedIncident(
                    incident_id=f"INC-CORR-{inc_idx:03d}",
                    root_candidate_device=best_root,
                    affected_devices=all_affected_devs,
                    affected_services=blast["affected_services"],
                    impact_score=impact,
                    alert_count=len(events),
                    window_start_epoch=bucket_ts,
                    window_end_epoch=bucket_ts + self.temporal_bucket_sec,
                    severity_label=sev_label,
                )
            )

        incidents.sort(key=lambda i: i.impact_score, reverse=True)
        return incidents

    def export_graph_json(self) -> dict:
        """Serialize nodes and directed edges for Topology Dashboard visualization."""
        return {
            "nodes": [
                {
                    "id": n,
                    "role": self.graph.nodes[n].get("role", ""),
                    "site": self.graph.nodes[n].get("site", ""),
                    "tier": self.graph.nodes[n].get("tier", 1),
                }
                for n in self.graph.nodes
            ],
            "edges": [{"source": u, "target": v} for u, v in self.graph.edges],
        }
