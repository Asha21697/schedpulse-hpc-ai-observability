# SchedPulse — Hybrid MPI+OpenMP Cluster Telemetry & Guardrailed AI Copilot

> **An end-to-end HPC & Kubernetes observability platform combining C++ hybrid parallel execution (`mpic++ -O3 -fopenmp`), predictive ML models, Isolation Forest anomaly detection, and a read-only bilingual (English + Hinglish) diagnostic copilot.**

---

## Live Observability Console

![SchedPulse Dashboard](docs/dashboard.png)

---

## 1. What This Project Does (Overview)

**SchedPulse** monitors, benchmarks, and diagnoses a **4-node Ubuntu Kubernetes cluster (`master`, `node1`, `node2`, `node3`)** running `100,000` workload scheduling traces:
- **Parallel Telemetry Aggregation:** Compiles and benchmarks C++ (`mpic++ -O3 -fopenmp`) across distributed nodes to measure real parallel speedups (`features.csv`, `benchmark.json`).
- **Predictive Scheduling Intelligence:** Forecasts queue wait times, node contention risks, and anomalous resource spikes before bottlenecks stall jobs.
- **Memory Right-Sizing:** Detects over-provisioned workloads (`57.35%` avg memory waste, `~52.1 GB` savable) across worker nodes.
- **Read-Only AI Copilot:** Answers operator queries in **English and Hinglish** via FastAPI (`/api/ask`) using deterministic, read-only tools.

---

## 2. Architecture & Data Flow

```text
[100K Workload Traces]
        |
        v
[1. C++ Hybrid Engine: mpic++ -O3 -fopenmp] ---> features.csv & benchmark.json
        |
        v
[2. ML & Anomaly Pipeline] --------------------> Wait Regressor | Contention Classifier | Isolation Forest
        |
        v
[3. FastAPI + Read-Only Copilot (ai_engine)] -> /api/benchmark & /api/ask (100% Guardrail Pass)
        |
        v
[4. Kubernetes UI (NodePort 32044)] -----------> Live Sparklines, Node Charts & Answer-Locked Copilot
```

---

## 3. Benchmarks & ML Performance (`100,000` Traces)

| Layer / Component | Configuration / Metric | Measured Result | Engineering Impact |
| :--- | :--- | :---: | :--- |
| **Serial Execution** | `1 Rank x 1 Thread` | `0.32592s` (`1.00x`) | Baseline reference |
| **OpenMP Parallel** | Shared-Memory Threads | `0.17325s` (`1.88x`) | Single-node multi-core speedup |
| **Hybrid MPI+OpenMP** | `3 Ranks x 4 Threads` | **`0.16042s` (`2.03x`)** | Peak distributed + shared-memory speedup |
| **Wait-Time Regressor** | Queue Wait Prediction | **`MAE: 27.68s`** | Accurate queue delay estimation |
| **Contention Classifier** | Risk Scoring (`node1`-`node3`) | **`ROC-AUC: 0.8689`** | Flags `node1` high contention (`42.60%`) |
| **Anomaly Detector** | Isolation Forest | **`3.0%` Anomalies** | Isolates outlier resource spikes |
| **Memory Right-Sizing** | Cluster RAM Audit | **`57.35%` Avg Waste** | **`~52.1 GB` recoverable RAM** |
| **AI Copilot Guardrails** | `eval_report.json` | **`100%` Pass Rate** | Blocks destructive/mutating actions |

---

## 4. Key Advantages

1. **Verified Hybrid Speedup:** Proves real `2.03x` C++ `MPI+OpenMP` gain instead of assuming thread scaling.
2. **Zero-Hallucination, Safe AI:** Strictly read-only tool routing (`get_benchmark_summary`, `get_node_pressure`, `get_top_waste_jobs`) prevents fabricated metrics or accidental pod/node deletion.
3. **Bilingual Operator UX + Answer Lock:** Supports both **English and Hinglish** and locks active answers (`Status: Answer LOCKED`) so 10-second background polling never overwrites responses mid-read.
4. **Resource-Friendly On-Demand Scaling:** Uses `sp-on` (`replicas=1`) and `sp-off` (`replicas=0`) so host VM RAM stays completely free when idle.

---

## 5. Current Limitations & Trade-Offs (Disadvantages)

1. **Read-Only Remediation:** By design, the copilot diagnoses issues and recommends right-sizing but does not auto-kill pods or auto-scale deployments without human approval.
2. **Trace-Driven Offline Replay:** Current ML models and C++ benchmarks run on `100,000` sampled scheduling traces rather than live streaming eBPF/Prometheus kernel metrics.
3. **Small-Cluster Communication Overhead:** On 3 worker nodes, MPI inter-node serialization slightly caps scaling beyond `2.03x` for lightweight traces.

---

## 6. Future Roadmap & Production Role

- **Live Slurm / Kubernetes Integration:** Connect directly to live Slurm `sacct` or Prometheus metrics for real-time job scheduling alerts.
- **Human-in-the-Loop Auto-Remediation:** Add approval-gated actions (e.g., generating right-sized Kubernetes YAML patches or Slurm memory flags).
- **Multi-Cluster & GPU Telemetry:** Extend C++ MPI aggregation to track GPU utilization (`NVML`) and multi-cluster job routing.

---

## 7. Quick Control Commands

```bash
sp-on      # Start SchedPulse pod (replicas=1) on Kubernetes NodePort 32044
sp-status  # Check pod placement and IP across worker nodes
sp-off     # Stop pod (replicas=0) to free VM memory when idle
```
