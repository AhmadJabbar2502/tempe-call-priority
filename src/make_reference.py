"""Build the reference profile the monitoring dashboard compares new calls against.

It records what the training data looked like: the share of each priority and of
each value of the monitored inputs, plus a few lookups the app uses (default
location details for each zone, which "how received" types are officer-initiated, and
how past calls of each call type were prioritized).

Usage:
    python src/make_reference.py                 # uses data/processed/train.parquet + val.parquet
    python src/make_reference.py --data data/sample/sample_calls_2024.csv

Output: models/reference_profile.json (small, safe to commit and copy into Docker).
"""

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "reference_profile.json"

# Inputs whose mix we watch for drift (lower-cardinality ones read best on a chart).
MONITORED = ["InitialCaseTypeGroup", "CallReceivedType", "ReportDistrict", "Zone",
             "PartOfDay", "OccurrenceWeekday", "OccurrenceHour"]
LOCATION = ["ReportBeat", "ReportDistrict", "CharacterArea", "PostalCode"]


def load(paths):
    frames = []
    for p in paths:
        p = Path(p)
        frames.append(pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p))
    return pd.concat(frames, ignore_index=True)


def shares(s):
    s = s.astype(str)
    return s.value_counts(normalize=True).round(6).to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=None,
                    help="files to profile (default: processed train + val)")
    args = ap.parse_args()

    if args.data:
        paths = args.data
    else:
        processed = ROOT / "data" / "processed"
        paths = [processed / "train.parquet", processed / "val.parquet"]
        if not all(p.exists() for p in paths):
            paths = [ROOT / "data" / "sample" / "sample_calls_2024.csv"]
            print("Processed data not found; using the 1,000-call sample instead.")

    df = load(paths)
    for c in LOCATION + ["Zone", "CallReceivedType", "CallReceivedGroup"]:
        df[c] = df[c].astype(str)

    zone_defaults = {}
    for zone, g in df.groupby("Zone"):
        zone_defaults[zone] = {c: g[c].mode().iat[0] for c in LOCATION}

    profile = {
        "built_on": str(date.today()),
        "source": [Path(p).name for p in paths],
        "n_rows": int(len(df)),
        "priority_share": shares(df["Priority"]),
        "feature_share": {c: shares(df[c]) for c in MONITORED},
        "zone_defaults": zone_defaults,
        "received_group": (df.groupby("CallReceivedType")["CallReceivedGroup"]
                           .agg(lambda s: s.mode().iat[0]).to_dict()),
        # how past calls of each type were prioritized, shown next to a suggestion
        "call_type_priority": {
            ct: {"n": int(len(g)),
                 "share": g["Priority"].astype(int).value_counts(normalize=True).round(4)
                           .sort_index().rename(str).to_dict()}
            for ct, g in df.groupby("InitialCaseType")},
    }
    OUT.write_text(json.dumps(profile, indent=1))
    print(f"Profiled {len(df):,} calls from {profile['source']} -> {OUT}")


if __name__ == "__main__":
    main()
