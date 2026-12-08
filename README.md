# SchedPulse — Hybrid MPI+OpenMP & Guardrailed AI Cluster Copilot

Built on a 4-node Ubuntu Kubernetes cluster (`master`, `node1`, `node2`, `node3`) combining C++ hybrid parallel aggregation (`MPI + OpenMP`), wait-time & contention ML models, Isolation Forest anomaly detection, and a read-only guardrailed diagnostic copilot.

## Highlights
- **HPC Engine:** `mpic++ -O3 -fopenmp` across cluster nodes (`features.csv`, `benchmark.json`).
- **ML & Anomaly:** Wait-time regressor (`MAE: 27.68s`), contention classifier (`ROC-AUC: 0.8689`), and anomaly detector (`3.0%`).
- **Guardrailed Copilot:** Read-only tool routing blocking destructive actions (`100%` pass rate in `eval_report.json`).
- **On-Demand App:** Served via FastAPI (`static/index.html`) when needed so VM memory stays free when idle.
