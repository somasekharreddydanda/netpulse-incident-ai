"""End-to-end FastAPI API tests for NetPulse."""

from pathlib import Path
from fastapi.testclient import TestClient
from configs.settings import PROJECT_ROOT, Settings
from netpulse.api.app import create_app


def test_netpulse_api_endpoints(tmp_path: Path) -> None:
    s = Settings(
        data_dir=PROJECT_ROOT / "data",
        sql_dir=PROJECT_ROOT / "sql",
        artifacts_dir=tmp_path / "artifacts",
        duckdb_path=tmp_path / "net.duckdb",
        checkpoint_db_path=tmp_path / "ckpt.db",
    )
    app = create_app(settings=s)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["status"] == "healthy"
        topo = client.get("/api/v1/topology").json()
        assert len(topo["nodes"]) == 13
        rca = client.post("/api/v1/rca/investigate", json={"device_id": "CORE-RTR-02"}).json()
        assert rca["root_candidate_device"] == "CORE-RTR-02"
