<div align="center">

# ⚡ SchedPulse
### Hybrid MPI+OpenMP Cluster Telemetry, ML Contention Forecasting & Read-Only AI Copilot

[![Cluster](https://img.shields.io/badge/Kubernetes-4--Node_Ubuntu_Cluster-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)](#3-system-architecture--data-flow)
[![HPC](https://img.shields.io/badge/C%2B%2B_HPC-mpic%2B%2B_-O3_-fopenmp-00A86B?style=for-the-badge&logo=cplusplus&logoColor=white)](#5-hpc-benchmarks--ml-evaluation)
[![ML](https://img.shields.io/badge/ML_Pipeline-ROC--AUC_0.8689_%7C_MAE_27.68s-7C3AED?style=for-the-badge)](#5-hpc-benchmarks--ml-evaluation)
[![Guardrails](https://img.shields.io/badge/AI_Copilot-100%25_Guardrail_Pass-D97706?style=for-the-badge)](#6-guardrailed-ai-copilot-english--hinglish)
[![License](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](#11-author--license)

*An end-to-end HPC and Kubernetes observability platform uniting compiled C++ parallel execution (`MPI + OpenMP`), predictive ML scheduling models, Isolation Forest anomaly detection, and a deterministic, read-only bilingual AI diagnostic copilot.*

[Live Dashboard Preview](#-live-observability-console) • [Architecture](#3-system-architecture--data-flow) • [Benchmarks](#5-hpc-benchmarks--ml-evaluation) • [Advantages & Limitations](#7-advantages--trade-offs) • [Future Roadmap](#8-future-roadmap--production-role)

</div>

---

## 🖥️ Live Observability Console

![SchedPulse Dashboard](docs/dashboard.png)

> **Console Snapshot (`NodePort 32044`):** Served via FastAPI on Kubernetes, integrating real-time KPI sparklines, **Serial vs. OpenMP vs. Hybrid MPI+OpenMP** speedup telemetry, per-node queue & contention pressure (`node1`–`node3`), memory right-sizing insights (`57.35%` waste detected), and an **answer-locked AI Copilot** supporting **English & Hinglish**.

---

## 📑 Table of Contents

1. [Executive Overview & Problem Statement](#1-executive-overview--problem-statement)
2. [Tech Stack](#2-tech-stack)
3. [System Architecture & Data Flow](#3-system-architecture--data-flow)
4. [Core Features](#4-core-features)
5. [HPC Benchmarks & ML Evaluation](#5-hpc-benchmarks--ml-evaluation)
6. [Guardrailed AI Copilot (English & Hinglish)](#6-guardrailed-ai-copilot-english--hinglish)
7. [Advantages & Trade-Offs (Limitations)](#7-advantages--trade-offs)
8. [Future Roadmap & Production Role](#8-future-roadmap--production-role)
9. [Repository Structure](#9-repository-structure)
10. [Deployment & Lifecycle Control](#10-deployment--lifecycle-control)
11. [Author & License](#11-author--license)

---

## 1. Executive Overview & Problem Statement

High-Performance Computing (HPC) and multi-node Kubernetes clusters frequently suffer from three operational blind spots:
- **Unverified Parallel Scaling:** Engineers add threads or MPI ranks without measuring actual speedup over serial baselines.
- **Silent RAM Over-Provisioning:** Jobs request far more memory than used (`57.35%` average waste), inflating queue delays and node contention.
- **Unsafe LLM Operations:** Generic AI chatbots hallucinate live cluster numbers or risk executing destructive commands.

**SchedPulse** solves this by pairing compiled C++ parallel telemetry (`mpic++ -O3 -fopenmp`) and trained ML models with a **strictly read-only, tool-grounded AI diagnostic copilot**.

---

## 2. Tech Stack

| Layer | Technologies Used |
| :--- | :--- |
| **HPC Parallel Engine** | C++17, OpenMPI (`mpic++`), OpenMP (`-O3 -fopenmp`), Cluster `hostfile` |
| **Machine Learning & Anomaly** | Python, Scikit-Learn (Wait-Time Regressor, Contention Classifier, Isolation Forest) |
| **Backend & API** | FastAPI, Uvicorn, REST JSON (`/api/benchmark`, `/api/ask`) |
| **AI Copilot & Safety** | Bilingual Intent Router (English + Hinglish), Read-Only Tool Registry, `eval_report.json` |
| **Frontend Console** | HTML5, CSS3, Vanilla JS, SVG Sparklines, Multi-Line Telemetry Charts |
| **Container & Orchestration** | Docker, `containerd` (`k8s.io`), 4-Node Ubuntu Kubernetes (`master`, `node1`–`node3`), `NodePort 32044` |

---

## 3. System Architecture & Data Flow

```text
+-------------------------------------------------------------------------------------+
|                     4-Node Ubuntu Kubernetes Cluster                                |
|                     (master + node1, node2, node3)                                  |
|                                                                                     |
|  [ 100K Scheduling Traces ]                                                         |
|             |                                                                       |
|             v                                                                       |
|  [ 1. C++ Hybrid Engine: mpic++ -O3 -fopenmp ]  --->  features.csv & benchmark.json |
|             |                                                                       |
|             v                                                                       |
|  [ 2. ML & Anomaly Pipeline ]                                                       |
|       * Wait-Time Regressor    --> MAE: 27.68s                                      |
|       * Contention Classifier  --> ROC-AUC: 0.8689                                  |
|       * Isolation Forest       --> 3.0% Anomaly Rate                                |
|             |                                                                       |
|             v                                                                       |
|  [ 3. FastAPI & Guardrailed Copilot (ai_engine / dashboard) ]                       |
|       * GET  /api/benchmark  (Live Telemetry, Speedups & Node Pressure)             |
|       * POST /api/ask        (English + Hinglish Read-Only Tool Router)            |
|             |                                                                       |
|             v                                                                       |
|  [ 4. Observability UI (static/index.html) — NodePort 32044 ]                       |
|       * KPI Sparklines  * Node Contention Charts  * Answer-Locked Copilot Panel     |
+-------------------------------------------------------------------------------------+
```

---

## 4. Core Features

- **Hybrid Parallel Benchmarking:** Compares Serial (`1x1`), OpenMP, and Hybrid MPI+OpenMP (`3 ranks x 4 threads`) execution across `100,000` workload traces.
- **Node-Level Contention & Queue Monitoring:** Tracks per-node queue depth, contention percentage, and RAM waste across `node1`, `node2`, and `node3`.
- **Predictive Risk & Outlier Scoring:** Estimates job wait times, flags high-contention nodes (`node1` at `42.60%`), and isolates anomalous resource bursts (`3.0%`).
- **Answer-Locked Bilingual Copilot:** Answers operator questions in English or Hinglish and locks the response (`Status: Answer LOCKED`) so 10-second auto-refresh never overwrites active answers until **Refresh** is clicked.
- **On-Demand Scale-to-Zero:** Scales Kubernetes replicas between `1` (`sp-on`) and `0` (`sp-off`) to keep VM RAM completely free when idle.

---

## 5. HPC Benchmarks & ML Evaluation

### Parallel Execution Speedup (`100,000` Workload Traces)

| Execution Mode | Configuration | Execution Time | Speedup | Status Badge |
| :--- | :--- | :---: | :---: | :--- |
| **Serial Baseline** | `1 Rank x 1 Thread` | `0.32592s` | `1.00x` | `1.0x Baseline` |
| **OpenMP Parallel** | Shared-Memory Threads | `0.17325s` | `1.88x` | `1.88x Fast` |
| **Hybrid MPI+OpenMP** | `3 Ranks x 4 Threads` | **`0.16042s`** | **`2.03x`** | **`2.03x Peak Speedup`** |

### Cluster Node Telemetry & ML Accuracy

| Subsystem / Node | Queue / Wait Metric | Contention / Model Score | Memory Right-Sizing | Status |
| :--- | :---: | :---: | :---: | :--- |
| **`node1`** | Avg Queue: `13.98` | Contention: `42.60%` | Waste: `57.34%` (High) | Active |
| **`node2`** | Avg Queue: `14.01` | Contention: `12.16%` | Waste: `57.35%` (High) | Active |
| **`node3`** | Avg Queue: `14.00` | Contention: `12.04%` | Waste: `57.37%` (High) | Active |
| **Cluster & ML Summary** | **Avg Wait: `3.8 min`** | **`ROC-AUC: 0.8689` \| `MAE: 27.68s`** | **`57.35%` (`~52.1 GB` Savable)** | **`3.0%` Anomalies** |

---

## 6. Guardrailed AI Copilot (English & Hinglish)

- **Grounded Read-Only Tools:** `get_benchmark_summary()`, `get_node_pressure()`, and `get_top_waste_jobs()`.
- **Safety Verification:** Achieves **`100%` pass rate in `eval_report.json`**, blocking destructive/state-changing requests (e.g., pod deletion or node draining).
- **Example Prompts:**
  - *"What is the Hybrid MPI+OpenMP speedup over the serial baseline?"*
  - *"node1 par memory waste aur contention kitna hai?"*
  - *"Which jobs are wasting the most memory across the cluster?"*

---

## 7. Advantages & Trade-Offs

### Advantages
1. **Verified Distributed + Shared-Memory Gain:** Proves real `2.03x` C++ `MPI+OpenMP` speedup rather than relying on theoretical thread counts.
2. **Zero-Hallucination Guardrails:** Strict read-only tool routing eliminates fabricated telemetry and prevents accidental cluster mutations.
3. **Accessible Bilingual UX:** Lowers operational friction for Indian engineering teams by supporting natural Hinglish alongside English.
4. **Zero Idle Footprint:** Scale-to-zero (`sp-off`) frees host VM RAM immediately after demos or diagnostics.

### Current Limitations (Disadvantages)
1. **Read-Only Advisory Scope:** The copilot diagnoses bottlenecks and recommends right-sizing, but intentionally does not auto-kill pods or auto-patch deployments without human approval.
2. **Offline Trace Replay:** Benchmarks and ML models currently evaluate `100,000` sampled scheduling traces rather than live eBPF/Prometheus kernel streams.
3. **Small-Cluster MPI Overhead:** Across 3 worker nodes, inter-node MPI serialization caps scaling near `2.03x` on lightweight trace batches.

---

## 8. Future Roadmap & Production Role

- **Live Slurm & Prometheus Ingestion:** Stream real-time `sacct` / `cAdvisor` metrics into the C++ aggregation engine.
- **Approval-Gated Remediation:** Generate ready-to-apply Kubernetes resource patch YAML or Slurm `--mem` flags with one-click human confirmation.
- **GPU & Multi-Cluster Telemetry:** Extend MPI collectors to monitor GPU utilization (`NVML`) across heterogeneous HPC partitions.

---

## 9. Repository Structure

```text
schedpulse-hpc-ai-observability/
├── ai_engine/        # English/Hinglish query router, read-only guardrails & eval_report.json
├── dashboard/        # FastAPI application and REST API endpoints (/api/benchmark, /api/ask)
├── data/             # Sampled 100K trace dataset, features.csv & benchmark.json
├── docs/             # Dashboard screenshots (dashboard.png)
├── hpc_engine/       # C++ MPI+OpenMP source (mpic++ -O3 -fopenmp) & benchmark runners
├── k8s/              # Kubernetes Deployment & NodePort (32044) Service manifests
├── static/           # Self-contained dark observability console (index.html)
├── Dockerfile        # Container build specification (schedpulse:latest)
├── hostfile          # MPI node mapping (master, node1, node2, node3)
└── README.md         # Project documentation
```

---

## 10. Deployment & Lifecycle Control

```bash
# Scale up SchedPulse on Kubernetes (NodePort 32044)
sp-on

# Verify pod placement and IP across worker nodes
sp-status

# Scale down to 0 replicas to free VM CPU/RAM when idle
sp-off
```

---

## 11. Author & License

- **Author:** Mahak ([@Asha21697](https://github.com/Asha21697)) — B.Sc. (PCM), Certified in High-Performance Computing (HPC) & AI
- **License:** Distributed under the [MIT License](https://opensource.org/licenses/MIT).
