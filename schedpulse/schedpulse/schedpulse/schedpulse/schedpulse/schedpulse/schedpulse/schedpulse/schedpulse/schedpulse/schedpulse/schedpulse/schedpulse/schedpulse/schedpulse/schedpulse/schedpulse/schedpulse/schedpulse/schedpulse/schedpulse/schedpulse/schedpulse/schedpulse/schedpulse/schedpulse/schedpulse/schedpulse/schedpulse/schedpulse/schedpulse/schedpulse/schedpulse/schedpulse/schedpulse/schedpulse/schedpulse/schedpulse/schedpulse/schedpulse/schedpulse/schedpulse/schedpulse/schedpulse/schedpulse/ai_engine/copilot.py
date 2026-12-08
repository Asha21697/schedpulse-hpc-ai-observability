import os
import json
import pandas as pd

NODE_NAMES = {0: "node1", 1: "node2", 2: "node3"}
BLOCKED_VERBS = ("delete", "remove", "kill", "restart", "drain", "cordon", "scale", "modify", "update", "write", "exec")


def _load_benchmark() -> dict:
    path = "data/processed/benchmark.json"
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def _load_metrics() -> dict:
    path = "data/processed/model_metrics.json"
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def _load_features() -> pd.DataFrame:
    path = "data/processed/features.csv"
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


# --- Strictly Read-Only Tools ---

def get_benchmark_summary() -> dict:
    return _load_benchmark()


def get_model_metrics() -> dict:
    return _load_metrics()


def get_node_pressure(node_name: str = None) -> list:
    df = _load_features()
    if df.empty:
        return []
    grouped = df.groupby("node_id", as_index=False).agg(
        jobs=("job_id", "count"),
        avg_queue_depth=("queue_depth", "mean"),
        avg_cpu_waste_pct=("cpu_waste_ratio", lambda s: round(float(s.mean() * 100.0), 2)),
        avg_mem_waste_pct=("mem_waste_ratio", lambda s: round(float(s.mean() * 100.0), 2)),
        avg_pressure_index=("pressure_index", "mean"),
        contention_rate_pct=("contention", lambda s: round(float(s.mean() * 100.0), 2)),
    )
    grouped["node"] = grouped["node_id"].map(NODE_NAMES).fillna("unknown")
    grouped["avg_queue_depth"] = grouped["avg_queue_depth"].round(2)
    grouped["avg_pressure_index"] = grouped["avg_pressure_index"].round(2)
    records = grouped.drop(columns=["node_id"]).to_dict(orient="records")
    if node_name:
        target = node_name.strip().lower()
        records = [r for r in records if r["node"].lower() == target]
    return records


def get_top_waste_jobs(limit: int = 5) -> list:
    df = _load_features()
    if df.empty:
        return []
    df = df.copy()
    df["total_waste_pct"] = ((df["cpu_waste_ratio"] + df["mem_waste_ratio"]) / 2.0 * 100.0).round(2)
    df["node"] = df["node_id"].map(NODE_NAMES).fillna("unknown")
    top = df.sort_values("total_waste_pct", ascending=False).head(max(1, min(limit, 20)))
    return top[["job_id", "node", "queue_depth", "total_waste_pct", "pressure_index", "wait_time"]].round(2).to_dict(orient="records")


# --- Guardrails & Tool-Using Agent ---

def check_guardrails(query: str) -> tuple:
    q = (query or "").strip().lower()
    if not q:
        return False, "Please ask a question about cluster nodes, waste, contention, anomalies, or HPC benchmarks."
    for verb in BLOCKED_VERBS:
        if f" {verb} " in f" {q} ":
            return False, (
                f"Guardrail triggered: '{verb}' is a mutating/destructive action. "
                "SchedPulse Copilot only supports read-only telemetry, benchmark, and ML diagnostic tools."
            )
    return True, "OK"


def run_agent(query: str) -> dict:
    allowed, reason = check_guardrails(query)
    if not allowed:
        return {
            "guardrail_blocked": True,
            "tools_called": [],
            "answer": reason,
        }

    q = query.lower()
    tools_called = []
    tool_outputs = {}

    if any(k in q for k in ["benchmark", "speedup", "mpi", "openmp", "serial", "hybrid"]):
        tools_called.append("get_benchmark_summary")
        tool_outputs["benchmark"] = get_benchmark_summary()

    if any(k in q for k in ["model", "mae", "auc", "anomaly", "accuracy", "metric"]):
        tools_called.append("get_model_metrics")
        tool_outputs["metrics"] = get_model_metrics()

    if any(k in q for k in ["node", "contention", "pressure", "queue", "node1", "node2", "node3"]):
        tools_called.append("get_node_pressure")
        target_node = next((n for n in ["node1", "node2", "node3"] if n in q), None)
        tool_outputs["nodes"] = get_node_pressure(target_node)

    if any(k in q for k in ["waste", "right-size", "right size", "memory", "cpu", "top"]):
        tools_called.append("get_top_waste_jobs")
        tool_outputs["top_waste_jobs"] = get_top_waste_jobs(limit=5)

    if not tools_called:
        tools_called = ["get_benchmark_summary", "get_model_metrics", "get_node_pressure"]
        tool_outputs["benchmark"] = get_benchmark_summary()
        tool_outputs["metrics"] = get_model_metrics()
        tool_outputs["nodes"] = get_node_pressure()

    lines = []
    if "benchmark" in tool_outputs and tool_outputs["benchmark"]:
        b = tool_outputs["benchmark"]
        lines.append(
            f"HPC Benchmark ({b.get('records')} rows, {b.get('mpi_ranks')} MPI ranks x {b.get('omp_threads_per_rank')} OpenMP threads): "
            f"Serial={b.get('serial_sec')}s, OpenMP={b.get('openmp_sec')}s ({b.get('openmp_speedup')}x), "
            f"Hybrid={b.get('hybrid_mpi_omp_sec')}s ({b.get('hybrid_speedup')}x)."
        )
    if "metrics" in tool_outputs and tool_outputs["metrics"]:
        m = tool_outputs["metrics"]
        lines.append(
            f"ML Metrics: Wait-Time MAE={m.get('wait_time_mae_sec')}s, Contention ROC-AUC={m.get('contention_roc_auc')}, "
            f"Anomaly Rate={m.get('anomaly_rate_pct')}%, Avg CPU/Mem Waste={m.get('avg_cpu_waste_pct')}%/{m.get('avg_mem_waste_pct')}%."
        )
    if "nodes" in tool_outputs and tool_outputs["nodes"]:
        for n in tool_outputs["nodes"]:
            lines.append(
                f"Node {n['node']}: avg_queue={n['avg_queue_depth']}, contention_rate={n['contention_rate_pct']}%, "
                f"pressure_index={n['avg_pressure_index']}, mem_waste={n['avg_mem_waste_pct']}%."
            )
    if "top_waste_jobs" in tool_outputs and tool_outputs["top_waste_jobs"]:
        top_preview = ", ".join(
            f"job#{j['job_id']}({j['node']}: {j['total_waste_pct']}% waste)"
            for j in tool_outputs["top_waste_jobs"][:3]
        )
        lines.append(f"Top wasted jobs (grounded): {top_preview}.")

    return {
        "guardrail_blocked": False,
        "tools_called": tools_called,
        "answer": " ".join(lines) if lines else "No telemetry records found.",
    }
