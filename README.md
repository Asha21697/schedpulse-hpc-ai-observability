# SchedPulse — Hybrid MPI+OpenMP & Guardrailed AI Cluster Copilot

Built on a 4-node Ubuntu Kubernetes cluster (`master`, `node1`, `node2`, `node3`) combining C++ hybrid parallel aggregation (`mpic++ -O3 -fopenmp`), wait-time & contention ML models, Isolation Forest anomaly detection, and a read-only guardrailed diagnostic copilot.

## Dashboard Preview

![SchedPulse Dashboard](docs/dashboard.png)

## Architecture Pipeline

`100K Traces` -> `C++ MPI+OpenMP Engine (features.csv, benchmark.json)` -> `ML & Anomaly Models` -> `FastAPI (/api/benchmark, /api/ask) + Read-Only Copilot` -> `Kubernetes NodePort 32044 UI (static/index.html)`

## Benchmarks & ML Metrics (100,000 Traces)

| Component / Mode | Result | Notes |
| :--- | :--- | :--- |
| **Serial Execution** | `0.32592s` | `1.0x Baseline` |
| **OpenMP Parallel** | `0.17325s` | `1.88x Fast` |
| **Hybrid MPI+OpenMP** | `0.16042s` | `2.03x Peak Speedup` (3 ranks x 4 threads) |
| **Wait-Time Regressor** | `MAE: 27.68s` | Queue wait prediction |
| **Contention Classifier** | `ROC-AUC: 0.8689` | `node1` (`42.60%`), `node2` (`12.16%`), `node3` (`12.04%`) |
| **Anomaly Detector** | `3.0%` anomalies | Isolation Forest |
| **Memory Right-Sizing** | `57.35%` avg waste | `~52.1 GB` potential savings |
| **AI Copilot** | `100%` eval pass | Read-only tools (`eval_report.json`), English + Hinglish, answer lock |

## On-Demand Control

Use `sp-on`, `sp-status`, and `sp-off` to scale pods up for demos and down (`0` replicas) when idle.
