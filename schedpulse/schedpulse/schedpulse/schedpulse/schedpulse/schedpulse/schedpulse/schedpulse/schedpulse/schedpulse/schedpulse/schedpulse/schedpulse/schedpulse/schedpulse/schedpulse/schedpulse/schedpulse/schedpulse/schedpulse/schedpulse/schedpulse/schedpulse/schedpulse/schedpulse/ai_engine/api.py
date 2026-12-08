import os
import json
import subprocess
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from ai_engine.copilot import run_agent

app = FastAPI(title="SchedPulse HPC + AI App", version="1.0.0")

FEATURE_COLS = ["node_id", "queue_depth", "cpu_waste_ratio", "mem_waste_ratio", "rolling_cpu_avg", "pressure_index"]

wait_model = joblib.load("data/models/wait_model.joblib") if os.path.exists("data/models/wait_model.joblib") else None
cont_model = joblib.load("data/models/cont_model.joblib") if os.path.exists("data/models/cont_model.joblib") else None
iso_model = joblib.load("data/models/iso_model.joblib") if os.path.exists("data/models/iso_model.joblib") else None


class PredictRequest(BaseModel):
    node_id: int = 0
    queue_depth: int = 22
    cpu_waste_ratio: float = 0.45
    mem_waste_ratio: float = 0.55
    rolling_cpu_avg: float = 84.0
    pressure_index: float = 120.0


class AskRequest(BaseModel):
    query: str


def _read_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


@app.get("/")
def serve_app():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    global wait_model, cont_model, iso_model
    if not (wait_model and cont_model and iso_model):
        wait_model = joblib.load("data/models/wait_model.joblib") if os.path.exists("data/models/wait_model.joblib") else None
        cont_model = joblib.load("data/models/cont_model.joblib") if os.path.exists("data/models/cont_model.joblib") else None
        iso_model = joblib.load("data/models/iso_model.joblib") if os.path.exists("data/models/iso_model.joblib") else None
    return {
        "status": "ok",
        "models_loaded": bool(wait_model and cont_model and iso_model),
        "benchmark_ready": os.path.exists("data/processed/benchmark.json"),
        "eval_ready": os.path.exists("data/processed/eval_report.json"),
    }


@app.get("/benchmark")
def get_benchmark():
    return _read_json("data/processed/benchmark.json")


@app.get("/metrics")
def get_metrics():
    return {
        "model_metrics": _read_json("data/processed/model_metrics.json"),
        "eval_report": _read_json("data/processed/eval_report.json"),
    }


@app.get("/node-summary")
def node_summary():
    path = "data/processed/features.csv"
    if not os.path.exists(path):
        return {"nodes": []}
    df = pd.read_csv(path)
    node_map = {0: "node1", 1: "node2", 2: "node3"}
    df["node"] = df["node_id"].map(node_map)
    grouped = df.groupby("node", as_index=False).agg(
        avg_queue=("queue_depth", lambda s: round(float(s.mean()), 2)),
        contention_pct=("contention", lambda s: round(float(s.mean() * 100), 2)),
        cpu_waste_pct=("cpu_waste_ratio", lambda s: round(float(s.mean() * 100), 2)),
        mem_waste_pct=("mem_waste_ratio", lambda s: round(float(s.mean() * 100), 2)),
    )
    return {"nodes": grouped.to_dict(orient="records")}


@app.post("/predict")
def predict(req: PredictRequest):
    if not (wait_model and cont_model and iso_model):
        return {"error": "Trained models not found in data/models/"}
    row = pd.DataFrame([{col: getattr(req, col) for col in FEATURE_COLS}])
    wait_pred = float(wait_model.predict(row)[0])
    cont_prob = float(cont_model.predict_proba(row)[0][1])
    anom_flag = bool(iso_model.predict(row)[0] == -1)
    return {
        "predicted_wait_time_sec": round(wait_pred, 2),
        "contention_probability": round(cont_prob, 4),
        "is_anomaly": anom_flag,
    }


@app.post("/ask")
def ask_agent(req: AskRequest):
    return run_agent(req.query)


@app.post("/run/hpc")
def run_hpc():
    res = subprocess.run(
        ["mpirun", "--hostfile", "hostfile", "-np", "3", "./hpc_engine/hybrid_aggregator", "data/raw/cluster_traces.csv", "data/processed/features.csv", "data/processed/benchmark.json", "4"],
        capture_output=True, text=True, timeout=60
    )
    return {"returncode": res.returncode, "stdout": res.stdout[-500:], "stderr": res.stderr[-500:]}


@app.post("/run/train")
def run_train():
    r1 = subprocess.run(["python3", "ai_engine/train_models.py"], capture_output=True, text=True, timeout=120)
    r2 = subprocess.run(["python3", "-m", "ai_engine.eval_agent"], capture_output=True, text=True, timeout=60)
    return {"train_rc": r1.returncode, "eval_rc": r2.returncode, "eval_out": r2.stdout[-500:]}
