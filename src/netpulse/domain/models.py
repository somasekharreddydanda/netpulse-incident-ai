"""Domain Pydantic models for telemetry ingestion, anomaly detection, severity scoring & RCA."""

from typing import Any
from pydantic import BaseModel, Field


class TelemetryEvent(BaseModel):
    event_id: str
    device_id: str
    device_role: str  # core_router | agg_switch | edge_gateway | access_node
    site_id: str
    event_ts_epoch: int
    ingest_ts_epoch: int
    latency_ms: float = Field(ge=0.0)
    packet_loss_pct: float = Field(ge=0.0, le=100.0)
    interface_errors: int = Field(ge=0)
    cpu_pct: float = Field(ge=0.0, le=100.0)
    utilization_pct: float = Field(ge=0.0, le=100.0)
    is_fault_injected: bool = False
    fault_label: str = "normal"


class SyslogEvent(BaseModel):
    log_id: str
    device_id: str
    event_ts_epoch: int
    facility: str
    severity: str  # INFO | WARN | ERROR | CRITICAL
    message: str


class AnomalyScore(BaseModel):
    device_id: str
    device_role: str
    window_start_epoch: int
    zscore_anomaly: bool
    iforest_score: float
    autoencoder_recon_error: float
    is_anomaly: bool
    triggered_metrics: list[str] = Field(default_factory=list)


class SeverityExplanation(BaseModel):
    device_id: str
    predicted_severity: int  # 0=low, 1=medium, 2=critical
    severity_label: str
    calibrated_probabilities: dict[str, float]
    top_shap_drivers: list[dict[str, Any]]


class CorrelatedIncident(BaseModel):
    incident_id: str
    root_candidate_device: str
    affected_devices: list[str]
    affected_services: list[str]
    impact_score: float
    alert_count: int
    window_start_epoch: int
    window_end_epoch: int
    severity_label: str


class RCARequest(BaseModel):
    incident_id: str | None = None
    device_id: str = "CORE-RTR-01"
    window_minutes: int = 30
    thread_id: str | None = None


class RemediationDecision(BaseModel):
    approved: bool
    operator_id: str
    comment: str = ""


class RCAResponse(BaseModel):
    thread_id: str
    incident_id: str
    status: str  # completed | awaiting_approval | rejected
    root_candidate_device: str
    blast_radius_devices: list[str]
    ranked_hypotheses: list[dict[str, Any]]
    supporting_evidence: dict[str, Any]
    pending_remediation: dict[str, Any] | None = None
    remediation_result: dict[str, Any] | None = None
    trace: list[str] = Field(default_factory=list)
