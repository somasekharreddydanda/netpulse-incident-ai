"""FastAPI inference, topology correlation, RCA & live interactive Topology Console for NetPulse."""

from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from configs.settings import PROJECT_ROOT, Settings, get_settings
from netpulse.agents.mcp_tools import NetworkRCAToolbox
from netpulse.agents.rca_agent import NetworkRCAAgent
from netpulse.correlation.topology_graph import NetworkTopologyCorrelator
from netpulse.domain.models import RCARequest, RCAResponse, RemediationDecision
from netpulse.models.severity import SeverityScoringEngine
from netpulse.warehouse.duckdb_executor import DuckDBTelemetryWarehouse


STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or get_settings()
    warehouse = DuckDBTelemetryWarehouse(db_path=active_settings.duckdb_path, sql_dir=active_settings.sql_dir)
    correlator = NetworkTopologyCorrelator()
    toolbox = NetworkRCAToolbox(warehouse=warehouse, correlator=correlator)
    rca_agent = NetworkRCAAgent(toolbox=toolbox, checkpoint_db_path=active_settings.checkpoint_db_path)

    sev_dir = active_settings.artifacts_dir / "severity_model"
    severity_engine = SeverityScoringEngine.load(sev_dir) if (sev_dir / "severity_meta.json").exists() else None

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        yield

    application = FastAPI(
        title="NetPulse Autonomous Network Incident Intelligence",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.warehouse = warehouse
    application.state.correlator = correlator
    application.state.rca_agent = rca_agent
    application.state.severity_engine = severity_engine

    @application.get("/", response_class=HTMLResponse)
    async def ui() -> HTMLResponse:
        idx = STATIC_DIR / "index.html"
        return HTMLResponse(idx.read_text(encoding="utf-8")) if idx.exists() else HTMLResponse("<h1>NetPulse API</h1>")

    @application.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "healthy",
            "duckdb_exists": active_settings.duckdb_path.exists(),
            "severity_model_loaded": application.state.severity_engine is not None,
        }

    @application.get("/api/v1/topology")
    async def get_topology() -> dict[str, Any]:
        return application.state.correlator.export_graph_json()

    @application.get("/api/v1/incidents/correlated")
    async def get_correlated_incidents() -> dict[str, Any]:
        rep = PROJECT_ROOT / "reports" / "streaming_and_correlation.json"
        if rep.exists():
            return json.loads(rep.read_text(encoding="utf-8"))
        return {"correlated_incidents": []}

    @application.post("/api/v1/severity/score")
    async def score_severity(features: dict[str, float]) -> dict[str, Any]:
        eng: SeverityScoringEngine | None = application.state.severity_engine
        if eng is None:
            raise HTTPException(status_code=503, detail="Severity model not trained yet; run pipelines.train_models.")
        return eng.explain_instance(features)

    @application.post("/api/v1/rca/investigate", response_model=RCAResponse)
    async def run_rca(req: RCARequest) -> RCAResponse:
        return await application.state.rca_agent.investigate(req)

    @application.post("/api/v1/rca/remediate/{thread_id}", response_model=RCAResponse)
    async def approve_remediation(thread_id: str, decision: RemediationDecision) -> RCAResponse:
        try:
            return await application.state.rca_agent.resolve_remediation(thread_id=thread_id, decision=decision)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return application


app = create_app()
