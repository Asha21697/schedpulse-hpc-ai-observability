import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest
from sklearn.metrics import mean_absolute_error, roc_auc_score

os.makedirs("data/models", exist_ok=True)
df = pd.read_csv("data/processed/features.csv")

feature_cols = ["node_id", "queue_depth", "cpu_waste_ratio", "mem_waste_ratio", "rolling_cpu_avg", "pressure_index"]
X = df[feature_cols]
y_wait = df["wait_time"]
y_cont = df["contention"]

X_train, X_test, yw_train, yw_test, yc_train, yc_test = train_test_split(
    X, y_wait, y_cont, test_size=0.2, random_state=42
)

wait_model = RandomForestRegressor(n_estimators=40, max_depth=10, n_jobs=-1, random_state=42)
wait_model.fit(X_train, yw_train)
wait_preds = wait_model.predict(X_test)
mae = float(mean_absolute_error(yw_test, wait_preds))

cont_model = RandomForestClassifier(n_estimators=40, max_depth=10, n_jobs=-1, random_state=42)
cont_model.fit(X_train, yc_train)
cont_probs = cont_model.predict_proba(X_test)[:, 1]
auc = float(roc_auc_score(yc_test, cont_probs))

iso_model = IsolationForest(n_estimators=60, contamination=0.03, n_jobs=-1, random_state=42)
iso_model.fit(X)
anom_flags = (iso_model.predict(X) == -1)
anomaly_rate_pct = float(np.mean(anom_flags) * 100.0)

joblib.dump(wait_model, "data/models/wait_model.joblib")
joblib.dump(cont_model, "data/models/cont_model.joblib")
joblib.dump(iso_model, "data/models/iso_model.joblib")

metrics = {
    "wait_time_mae_sec": round(mae, 3),
    "contention_roc_auc": round(auc, 4),
    "anomaly_rate_pct": round(anomaly_rate_pct, 2),
    "avg_cpu_waste_pct": round(float(df["cpu_waste_ratio"].mean() * 100.0), 2),
    "avg_mem_waste_pct": round(float(df["mem_waste_ratio"].mean() * 100.0), 2)
}

with open("data/processed/model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("Trained & saved models in data/models/:", json.dumps(metrics))
