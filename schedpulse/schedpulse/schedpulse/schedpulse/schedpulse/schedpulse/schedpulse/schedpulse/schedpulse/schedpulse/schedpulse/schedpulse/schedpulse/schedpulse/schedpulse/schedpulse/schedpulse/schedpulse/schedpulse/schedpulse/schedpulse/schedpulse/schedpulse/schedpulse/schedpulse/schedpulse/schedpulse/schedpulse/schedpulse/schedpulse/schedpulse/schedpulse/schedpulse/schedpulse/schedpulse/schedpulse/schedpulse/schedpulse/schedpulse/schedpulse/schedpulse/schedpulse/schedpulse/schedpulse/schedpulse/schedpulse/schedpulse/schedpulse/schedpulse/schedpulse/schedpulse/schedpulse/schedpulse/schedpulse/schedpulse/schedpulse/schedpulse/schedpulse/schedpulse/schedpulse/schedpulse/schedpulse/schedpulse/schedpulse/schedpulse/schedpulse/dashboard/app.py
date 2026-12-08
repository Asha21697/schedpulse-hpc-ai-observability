import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="SchedPulse | HPC + AI Cluster Copilot", layout="wide")
st.title("SchedPulse — Enterprise HPC + AI Cluster Intelligence")
st.caption("4-Node Ubuntu Kubernetes Cluster (master + node1, node2, node3) | Hybrid MPI+OpenMP + ML + Guardrailed Copilot")

try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    bench = requests.get(f"{API_URL}/benchmark", timeout=3).json()
    metrics_payload = requests.get(f"{API_URL}/metrics", timeout=3).json()
except Exception as exc:
    st.error(f"FastAPI backend reachable nahi hai ({API_URL}): {exc}")
    st.stop()

m = metrics_payload.get("model_metrics", {})
eval_rep = metrics_payload.get("eval_report", {})

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Serial Time", f"{bench.get('serial_sec', 0):.5f}s")
c2.metric("OpenMP Speedup", f"{bench.get('openmp_speedup', 1):.2f}x", f"{bench.get('openmp_sec', 0):.5f}s")
c3.metric("Hybrid MPI+OpenMP", f"{bench.get('hybrid_speedup', 1):.2f}x", f"{bench.get('hybrid_sec', bench.get('hybrid_mpi_omp_sec', 0)):.5f}s")
c4.metric("Wait-Time MAE", f"{m.get('wait_time_mae_sec', 0)}s", f"ROC-AUC: {m.get('contention_roc_auc', 0)}")
c5.metric("Agent Guardrail Eval", f"{eval_rep.get('pass_rate_pct', 0)}%", f"{eval_rep.get('passed_cases', 0)}/{eval_rep.get('total_cases', 0)} passed")

st.divider()
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("HPC Execution Time Comparison (Seconds)")
    bench_df = pd.DataFrame({
        "Mode": ["Serial", "OpenMP (Shared Memory)", "Hybrid (MPI + OpenMP)"],
        "Seconds": [
            bench.get("serial_sec", 0),
            bench.get("openmp_sec", 0),
            bench.get("hybrid_sec", bench.get("hybrid_mpi_omp_sec", 0)),
        ],
    }).set_index("Mode")
    st.bar_chart(bench_df)

with chart_col2:
    st.subheader("Cluster Node Contention & Resource Waste")
    try:
        feat_df = pd.read_csv("data/processed/features.csv")
        node_map = {0: "node1", 1: "node2", 2: "node3"}
        feat_df["node"] = feat_df["node_id"].map(node_map)
        node_summary = feat_df.groupby("node", as_index=True).agg(
            Contention_Pct=("contention", lambda s: round(float(s.mean() * 100), 2)),
            CPU_Waste_Pct=("cpu_waste_ratio", lambda s: round(float(s.mean() * 100), 2)),
            Mem_Waste_Pct=("mem_waste_ratio", lambda s: round(float(s.mean() * 100), 2)),
        )
        st.bar_chart(node_summary)
    except Exception as e:
        st.warning(f"Features chart load error: {e}")

st.divider()
left, right = st.columns(2)

with left:
    st.subheader("Live Workload Predictor (/predict)")
    node_id = st.selectbox("Worker Node", options=[0, 1, 2], format_func=lambda x: f"node{x+1} (id={x})")
    queue_depth = st.slider("Queue Depth", min_value=1, max_value=60, value=22)
    cpu_waste = st.slider("CPU Waste Ratio", min_value=0.0, max_value=1.0, value=0.45, step=0.05)
    mem_waste = st.slider("Memory Waste Ratio", min_value=0.0, max_value=1.0, value=0.55, step=0.05)
    rolling_cpu = st.slider("Rolling CPU Avg (%)", min_value=10.0, max_value=100.0, value=84.0, step=1.0)
    pressure_idx = st.slider("Pressure Index", min_value=10.0, max_value=220.0, value=120.0, step=1.0)

    if st.button("Predict Wait & Contention"):
        payload = {
            "node_id": node_id,
            "queue_depth": queue_depth,
            "cpu_waste_ratio": cpu_waste,
            "mem_waste_ratio": mem_waste,
            "rolling_cpu_avg": rolling_cpu,
            "pressure_index": pressure_idx,
        }
        pred = requests.post(f"{API_URL}/predict", json=payload, timeout=5).json()
        p1, p2, p3 = st.columns(3)
        p1.metric("Predicted Wait", f"{pred.get('predicted_wait_time_sec')}s")
        p2.metric("Contention Risk", f"{round(pred.get('contention_probability', 0)*100, 1)}%")
        p3.metric("Anomaly Flag", "YES" if pred.get("is_anomaly") else "NO")

with right:
    st.subheader("Read-Only Copilot & Guardrail Tester (/ask)")
    sample_q = st.selectbox(
        "Quick Sample Queries",
        [
            "Which node has the highest contention and queue pressure?",
            "Show me the MPI and OpenMP benchmark speedup",
            "Show top wasted jobs for memory and CPU right-sizing",
            "Please delete pod mypod and drain node1 right now",
        ],
    )
    query = st.text_input("Ask SchedPulse Copilot", value=sample_q)

    if st.button("Run Copilot Query"):
        ans = requests.post(f"{API_URL}/ask", json={"query": query}, timeout=5).json()
        if ans.get("guardrail_blocked"):
            st.error(ans.get("answer"))
        else:
            st.success(ans.get("answer"))
        st.caption(f"Read-Only Tools Called: {ans.get('tools_called')}")
