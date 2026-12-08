# SchedPulse — Hybrid MPI+OpenMP & Guardrailed AI Cluster Copilot

Built on a 4-node Ubuntu Kubernetes cluster (`master`, `node1`, `node2`, `node3`) combining C++ hybrid parallel aggregation (`MPI + OpenMP`), wait-time & contention ML models, Isolation Forest anomaly detection, and a read-only guardrailed diagnostic copilot.

## Dashboard Preview

![SchedPulse Dashboard](docs/dashboard.png)

## Key Metrics & Benchmarks (100,000 Traces)

| Mode / Component | Metric / Time | Speedup / Notes |
| :--- | :--- | :--- |
| **Serial Execution** | `0.32592s` | `1.0x Baseline` |
| **OpenMP Parallel** | `0.17325s` | `1.88x Fast` |
| **Hybrid MPI+OpenMP** | `0.16042s` | `2.03x Peak Speedup` (3 ranks x 4 threads) |
| **Wait-Time Regressor** | `MAE: 27.68s` | Queue wait prediction |
| **Contention Classifier** | `ROC-AUC: 0.8689` | Scheduling contention risk |
| **Anomaly Detector** | `3.0%` anomalies | Isolation Forest outlier detection |
| **Memory Right-Sizing** | `57.35%` avg waste | `~52.1 GB` potential savings (`node1`-`node3`) |
| **AI Copilot Guardrails** | `100%` eval pass | Read-only tools (`eval_report.json`), English + Hinglish, answer lock |

## Architecture & Workflow

- **HPC Engine:** `mpic++ -O3 -fopenmp` across cluster nodes (`features.csv`, `benchmark.json`).
- **Backend & UI:** FastAPI (`/api/benchmark`, `/api/ask`) serving `static/index.html` via Kubernetes `NodePort 32044`.
- **AI Copilot:** Grounded read-only tool routing (`get_benchmark_summary`, `get_node_pressure`, `get_top_waste_jobs`) with `Ask` lock and manual `Refresh`.
- **On-Demand Control:** Use `sp-on`, `sp-off`, and `sp-status` to scale pods up for demos and down (`0` replicas) when idle.
