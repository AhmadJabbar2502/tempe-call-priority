"""Save the held-out 2025 calls as a small file the monitoring dashboard ships with.

The deployed app has no access to data/processed/ and its prediction log starts empty
on every redeploy, so the dashboard uses this file to show a full year of monitoring.
Only the model's inputs, the call time and the assigned priority are kept.

Usage: python src/make_monitoring_sample.py   -> data/sample/monitoring_2025.parquet (~2 MB)
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample" / "monitoring_2025.parquet"


def main():
    info = json.loads((ROOT / "models" / "model_info.json").read_text())
    df = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")
    df = df[info["features"] + ["OccurrenceDatetime", "Priority"]].copy()
    for c in info["feature_types"]["categorical"]:
        df[c] = df[c].astype(str).astype("category")  # smaller file
    df.to_parquet(OUT, index=False, compression="zstd")
    print(f"Saved {len(df):,} calls -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
