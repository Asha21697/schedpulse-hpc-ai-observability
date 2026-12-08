import os
import numpy as np
import pandas as pd

os.makedirs("data/raw", exist_ok=True)
np.random.seed(42)

N = 100000
node_id = np.random.choice([0, 1, 2], size=N, p=[0.42, 0.35, 0.23])  # node1=0, node2=1, node3=2
queue_depth = np.random.poisson(lam=14, size=N)
req_cpu = np.random.choice([1, 2, 4, 8, 16], size=N, p=[0.25, 0.30, 0.25, 0.15, 0.05])
req_mem_gb = req_cpu * np.random.choice([1.0, 2.0, 4.0], size=N, p=[0.3, 0.5, 0.2])

efficiency = np.random.beta(a=2.2, b=3.0, size=N)
used_cpu = np.round(req_cpu * efficiency, 2)
used_mem_gb = np.round(req_mem_gb * np.clip(efficiency + np.random.normal(0, 0.1, N), 0.05, 1.0), 2)

node_cpu_util = np.clip(35 + queue_depth * 2.1 + (node_id == 0) * 12 + np.random.normal(0, 8, N), 5, 99.5)
io_wait_pct = np.clip(2 + (node_cpu_util > 75) * 14 + np.random.exponential(3, N), 0.1, 65.0)

wait_time_sec = np.maximum(
    0,
    queue_depth * 11.5 + (node_cpu_util > 80) * 95 + req_cpu * 4.2 + np.random.normal(0, 15, N)
)

contention = ((node_cpu_util > 82) | (io_wait_pct > 18)).astype(int)

df = pd.DataFrame({
    "job_id": np.arange(1, N + 1),
    "node_id": node_id,
    "queue_depth": queue_depth,
    "req_cpu": req_cpu,
    "used_cpu": used_cpu,
    "req_mem_gb": req_mem_gb,
    "used_mem_gb": used_mem_gb,
    "node_cpu_util": np.round(node_cpu_util, 2),
    "io_wait_pct": np.round(io_wait_pct, 2),
    "wait_time_sec": np.round(wait_time_sec, 2),
    "contention": contention
})

df.to_csv("data/raw/cluster_traces.csv", index=False)
print(f"Generated {N} cluster trace rows -> data/raw/cluster_traces.csv")
