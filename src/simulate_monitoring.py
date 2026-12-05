"""Replay a set of calls through the final model and write them to the monitoring log.

This stands in for live use: it is how the monitoring dashboard gets a year of
predictions to show. By default it replays the held-out 2025 calls month by month.

Usage:
    python src/simulate_monitoring.py                    # data/processed/test.parquet (2025)
    python src/simulate_monitoring.py --data data/sample/sample_calls_2024.csv
    python src/simulate_monitoring.py --clear            # start the log from scratch
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from common import LOG_PATH, load_info, load_model, log_predictions, prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--clear", action="store_true", help="delete the existing log first")
    args = ap.parse_args()

    path = Path(args.data) if args.data else ROOT / "data" / "processed" / "test.parquet"
    if not path.exists():
        path = ROOT / "data" / "sample" / "sample_calls_2024.csv"
        print(f"Test data not found; replaying the sample instead ({path.name}).")
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)

    if args.clear and LOG_PATH.exists():
        LOG_PATH.unlink()

    info, model = load_info(), load_model()
    df = prepare(df)
    df["OccurrenceDatetime"] = pd.to_datetime(df["OccurrenceDatetime"])
    for month, g in df.sort_values("OccurrenceDatetime").groupby(
            df["OccurrenceDatetime"].dt.to_period("M")):
        preds = model.predict(g[info["features"]])
        log_predictions(g, preds, source=f"replay:{path.name}")
        print(f"{month}: logged {len(g):,} calls")
    print(f"Log: {LOG_PATH}")


if __name__ == "__main__":
    main()
