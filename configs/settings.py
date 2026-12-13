"""Configuration settings for NetPulse Incident Intelligence Platform."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NETPULSE_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "local"
    data_dir: Path = PROJECT_ROOT / "data"
    sql_dir: Path = PROJECT_ROOT / "sql"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    duckdb_path: Path = PROJECT_ROOT / "artifacts" / "netpulse.duckdb"
    checkpoint_db_path: Path = PROJECT_ROOT / "artifacts" / "netpulse_checkpoints.db"
    mlflow_uri: str = f"file:{(PROJECT_ROOT / 'mlruns').as_posix()}"

    gcp_project: str = "your-gcp-project-id"
    bq_dataset: str = "netpulse_telemetry"
    kafka_bootstrap: str = "localhost:9092"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.artifacts_dir.mkdir(parents=True, exist_ok=True)
    return s
