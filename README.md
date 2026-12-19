# NetPulse — Autonomous Network Incident Intelligence & Topology-Aware RCA Platform

**Which detector catches network faults quickly without too many false alarms?**

After preparing the telemetry and models, run `python -m benchmarks.anomaly_detector_benchmark`. Compare F1 and mean detection delay in `reports/anomaly_benchmark.json`. A delay of `-1` means no delay samples were available. Exclude it when ranking detectors by speed.

[Read the evaluation code](benchmarks/anomaly_detector_benchmark.py) · [Explore my other AI projects](https://github.com/somasekharreddydanda)


> Production-style AIOps incident intelligence platform combining Kafka/Beam event-time streaming, BigQuery/DuckDB analytical SQL features, multi-algorithm anomaly detection, calibrated XGBoost+TreeSHAP severity scoring, NetworkX topology correlation, and LangGraph+MCP root-cause investigation with HITL remediation gates.

---

## 1. Real-World Business Problem

Telecom and cloud backbone operators experience noisy, cascading alert storms across hierarchical routers, aggregation switches, and edge gateways. Isolated threshold alerts miss upstream root causes, flood on-call engineers with false alarms, and slow down Mean Time to Resolution (MTTR).

## 2. Proposed Solution

**NetPulse** delivers an end-to-end, locally runnable AIOps pipeline with GCP cloud parity:
- **Event-Time Streaming Pipeline (`src/netpulse/streaming/`):** Validates telemetry & syslog schemas, deduplicates by `event_id`, tracks event-time watermarks, handles late-arriving records within `allowed_lateness_sec=120`, quarantines malformed/stale records, and aggregates into 60-second windows (plus optional Apache Beam `DataflowRunner` and Kafka/Redpanda compose service).
- **BigQuery SQL & DuckDB Execution (`sql/bigquery/`, `src/netpulse/warehouse/`):** Partitioned/clustered BigQuery DDL and analytical feature SQL using CTEs, `LAG` variables, EWMA-style baselines, and **robust MAD Z-scores**—executed identically locally via **DuckDB**.
- **Multi-Paradigm Anomaly Detection (`src/netpulse/models/anomaly.py`):** Compares role-conditioned `StatisticalRobustZDetector`, pure-NumPy `IsolationTreeEnsemble` (Isolation Forest), `PyTorchAutoencoderDetector`, and a majority ensemble on Precision, Recall, FPR, and Detection Delay across device tiers.
- **Fault Severity Scoring (`src/netpulse/models/severity.py`):** Multi-table Telstra-schema disruption dataset joined chronologically without target leakage, scored with an Optuna-tuned **XGBoost Booster**, post-hoc temperature calibration, and exact native **TreeSHAP** explanations.
- **Topology Correlation & LangGraph RCA Agent (`src/netpulse/correlation/`, `src/netpulse/agents/`):** NetworkX directed topology graph correlates concurrent alerts into impact-ranked incidents; a stateful LangGraph + **MCPServer** (`4` typed tools) agent ranks candidate root causes with quantitative telemetry/syslog evidence and gates BGP traffic-drain remediation behind **HITL approval**.

---

## 3. System Architecture

```mermaid
flowchart TB
    STR[Telemetry + Syslog Stream] --> BEAM[EventTimeWindowProcessor / Beam & Kafka]
    BEAM -->|Valid 60s Windows| DUCK[(DuckDB Local / BigQuery Partitioned Tables)]
    BEAM -->|Malformed / Too Late| DLQ[(Quarantine Log)]
    DUCK --> SQL[CTEs, Lags, EWMA & Robust MAD Z-Score SQL]
    SQL --> ANOM[Anomaly Detectors: Robust-Z / Isolation Forest / PyTorch AE]
    SQL --> SEV[Calibrated XGBoost + Optuna + TreeSHAP Severity Scorer]
    ANOM --> NX[NetworkX Topology Graph & Temporal Correlation]
    NX --> RCA[LangGraph + MCP RCA Agent]
    DUCK --> RCA
    RCA -->|High Impact| HITL{HITL Approval: BGP Drain}
    RCA --> API[FastAPI + Live Topology Console UI]
```

---

## 4. Quick Start (Local Execution)

```bash
pip install -e ".[dev]"

# 1. Generate synthetic telemetry stream (with late/dup events & cascading faults)
python -m pipelines.generate_telemetry_stream

# 2. Run event-time streaming windowing, DuckDB SQL features & NetworkX correlation
python -m pipelines.run_streaming_pipeline

# 3. Train Anomaly Detectors & Optuna-tuned Calibrated XGBoost + TreeSHAP Severity Scorer
python -m pipelines.train_models

# 4. Run multi-detector benchmark across device roles
python -m benchmarks.anomaly_detector_benchmark

# 5. Launch FastAPI & Interactive Topology Console
uvicorn netpulse.api.app:app --host 127.0.0.1 --port 8001
```

Open **`http://127.0.0.1:8001/`** for the Topology & RCA Dashboard or **`http://127.0.0.1:8001/docs`** for OpenAPI docs.

---

## 5. Measured Evaluation Results

### 5.1 Streaming & Topology Correlation (`pipelines/run_streaming_pipeline.py`)
- **Stream Ingestion (`2,221` raw events):** `2,165` valid events aggregated into `1,080` 60-second windows, `54` duplicates dropped, `5` out-of-order late events accepted within watermark tolerance, `1` malformed schema quarantined, and `1` beyond-lateness record dropped.
- **Incident Correlation:** Top correlated incident (`INC-CORR-005`) traced `25` cascading alerts across `6` devices and `3` customer services (`svc-cloud-ingress`, `svc-enterprise-vpn`, `svc-payments-api`) back to upstream `CORE-RTR-01` (`impact_score=29.0`, `Critical`).

### 5.2 Anomaly Detection Benchmark (`benchmarks/anomaly_detector_benchmark.py`, 648 Eval Windows, 41 Fault Windows)

| Detector | Precision | Recall | F1 | False-Alarm Rate | Detection Delay |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `statistical_robust_z` (Role-Conditioned) | `0.9111` | `1.0000` | `0.9535` | `0.0066` | `0.0 s` |
| `isolation_forest_numpy` | `0.6508` | `1.0000` | `0.7885` | `0.0362` | `0.0 s` |
| `pytorch_autoencoder` | `0.5616` | `1.0000` | `0.7193` | `0.0527` | `0.0 s` |
| `majority_ensemble` | `0.6833` | `1.0000` | `0.8119` | `0.0313` | `0.0 s` |

*Key Insight:* Role-conditioned statistical thresholds outperformed global unsupervised thresholds on low-baseline `core_router` nodes (`0.2941` ensemble precision on core vs. `0.9474` on `agg_switch`), illustrating why per-tier contamination tuning is essential in multi-role networks.

### 5.3 Fault Severity Scoring (`pipelines/train_models.py`, Chronological Split: 975 / 225 / 300)
- **Test Accuracy:** `0.7867` | **Test Macro-F1:** `0.7451` | **Calibrated ECE:** `0.0741`
- **Top Global TreeSHAP Drivers:** `log_volume` (`0.8051`), `log_feature_tier` (`0.4531`), `outage_duration_min` (`0.4084`), `resource_diversity` (`0.3284`), `is_core_resource` (`0.3215`).

---

## 6. Testing & Cloud Deployment

```bash
pytest -v
```
Reference **GCP Terraform** (`infrastructure/terraform/gcp/`) provisions least-privilege Service Accounts, BigQuery dataset, and Cloud Run v2 API deployment. `docker-compose.yml` provides local Redpanda (Kafka-compatible) + FastAPI orchestration.

## 7. License

MIT License — see [LICENSE](LICENSE).
