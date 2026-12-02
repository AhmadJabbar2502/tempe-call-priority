"""Pull Tempe Police Calls for Service (2022-2025) from the City of Tempe open data API.

Source: Tempe open data portal, "Police Transparency - Calls for Service - All Data"
ArcGIS FeatureServer layer 0 (NIBRS reporting period, 2022 - present).

The service returns at most 2,000 records per request, so we page through the
results with resultOffset / resultRecordCount until every record is fetched.

Usage:
    python src/ingest.py                      # 2022-2025 -> data/raw/calls.parquet
    python src/ingest.py --start 2024 --end 2024 --out data/raw/calls_2024.parquet
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

LAYER_URL = (
    "https://services.arcgis.com/lQySeXwbBg53XWDi/arcgis/rest/services/"
    "Calls_For_Service/FeatureServer/0/query"
)
PAGE_SIZE = 2000  # the service's maxRecordCount
DATE_FIELDS = ["OccurrenceDatetime", "CreatedOn", "LastEditedOn"]
SKIP_FIELDS = {"WKT", "Disclaimer"}  # large text fields we never use


def get_json(params, retries=5):
    """GET the query endpoint, retrying on network errors and ArcGIS error payloads."""
    for attempt in range(retries):
        try:
            r = requests.get(LAYER_URL, params={**params, "f": "json"}, timeout=60)
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                raise RuntimeError(data["error"])
            return data
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"  request failed ({e}); retrying in {wait}s")
            time.sleep(wait)


def list_fields():
    meta = requests.get(LAYER_URL.rsplit("/query", 1)[0], params={"f": "json"}, timeout=60).json()
    return [f["name"] for f in meta["fields"] if f["name"] not in SKIP_FIELDS]


def fetch_page(where, fields, offset):
    data = get_json({
        "where": where,
        "outFields": ",".join(fields),
        "returnGeometry": "false",
        "orderByFields": "OBJECTID",  # stable order is required for offset paging
        "resultOffset": offset,
        "resultRecordCount": PAGE_SIZE,
    })
    return [f["attributes"] for f in data["features"]]


def ingest(start_year, end_year, workers=4):
    where = f"OccurrenceYear >= {start_year} AND OccurrenceYear <= {end_year}"
    fields = list_fields()
    total = get_json({"where": where, "returnCountOnly": "true"})["count"]
    offsets = list(range(0, total, PAGE_SIZE))
    print(f"{total:,} records for {start_year}-{end_year}; fetching {len(offsets)} pages")

    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for page in pool.map(lambda o: fetch_page(where, fields, o), offsets):
            rows.extend(page)
            done += 1
            if done % 25 == 0 or done == len(offsets):
                print(f"  {done}/{len(offsets)} pages, {len(rows):,} rows")

    df = pd.DataFrame(rows, columns=fields)
    for col in DATE_FIELDS:
        if col in df:
            # ArcGIS returns epoch milliseconds in UTC; Tempe is always UTC-7 (no DST)
            df[col] = (pd.to_datetime(df[col], unit="ms", utc=True)
                         .dt.tz_convert("America/Phoenix").dt.tz_localize(None))

    df = df.drop_duplicates("OBJECTID")
    if len(df) != total:
        print(f"WARNING: expected {total:,} rows but got {len(df):,}")
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=int, default=2022)
    p.add_argument("--end", type=int, default=2025)
    p.add_argument("--out", default="data/raw/calls.parquet")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    df = ingest(args.start, args.end, args.workers)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df):,} rows x {df.shape[1]} cols to {out}")


if __name__ == "__main__":
    main()
