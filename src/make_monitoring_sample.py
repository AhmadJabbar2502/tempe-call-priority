"""Save the held-out 2025 calls as a small file the monitoring dashboard ships with.

The deployed app has no access to data/processed/ and its prediction log starts empty
on every redeploy, so the dashboard uses this file to show a full year of monitoring.
It keeps the model's inputs, the call time, the assigned priority and the model's
prediction. Predictions are made here, not in the app: scoring 134k calls in the app
needs more memory than the free Render server has (512 MB).

Usage: python src/make_monitoring_sample.py   -> data/sample/monitoring_2025.parquet (~2 MB)
"""

import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample" / "monitoring_2025.parquet"


def main():
    info = json.loads((ROOT / "models" / "model_info.json").read_text())
    df = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")
    df = df[info["features"] + ["OccurrenceDatetime", "Priority"]].copy()
    cat = info["feature_types"]["categorical"]
    df[cat] = df[cat].astype(str)
    model = joblib.load(ROOT / "models" / "logistic_regression.pkl")
    df["PredictedPriority"] = model.predict(df[info["features"]]).astype("int8")
    for c in cat:
        df[c] = df[c].astype("category")  # smaller file and less memory in the app
    df.to_parquet(OUT, index=False, compression="zstd")
    print(f"Saved {len(df):,} calls -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
