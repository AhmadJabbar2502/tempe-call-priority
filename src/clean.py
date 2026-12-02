"""Clean the raw Tempe calls data and split it by year (step 4 of the plan).

Reads  data/raw/calls.parquet   (made by src/ingest.py)
Writes data/processed/calls_clean.parquet   all cleaned rows
       data/processed/train.parquet         2022-2023  (fit models)
       data/processed/val.parquet           2024       (compare models)
       data/processed/test.parquet          2025       (final score)
       data/processed/categories.json       kept call types / places, for the app
       reports/clean_summary.txt            what was removed and why

Usage: python src/clean.py
"""

import json
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/calls.parquet")
OUT = Path("data/processed")

# Filled in only after police respond, or database bookkeeping -> leakage / useless
AFTER_CALL_COLS = [
    "FinalCaseType", "FinalCaseTypeTrans", "FinalCaseTypeGroup", "CallType", "CallCategory",
    "UnitID1", "UnitID2", "UnitID3", "ReportFlag", "CaseStatus", "ClearedBy", "ClearedByTrans",
    "CreatedOn", "LastEditedOn",
]
# Duplicates of other columns, mostly empty, or not useful
OTHER_DROP_COLS = [
    "HowReceived",                   # code version of CallReceivedType
    "XCoordinate", "YCoordinate",    # same location as Latitude/Longitude
    "Latitude", "Longitude",         # 9% missing; Zone/Beat/etc. cover location
    "Grid", "CensusTractID",         # very detailed location, 400+ values each
    "ParkName", "NeighborhoodName",  # 95% / 81% empty
    "ObfuscatedAddress",             # ~9,700 blurred addresses
    "OccurrenceDatePart",            # day of month (1-31)
    "OccurrenceWeek",                # week of year
    "OBJECTID",                      # database row number
]

LOCATION_COLS = ["Zone", "ReportBeat", "ReportDistrict", "CharacterArea", "PostalCode"]
TEXT_COLS = LOCATION_COLS + [
    "InitialCaseType", "InitialCaseTypeTrans", "InitialCaseTypeGroup",
    "CallReceivedType", "CallReceivedGroup", "OccurrenceWeekday", "PlaceName",
]

MIN_CALL_TYPE_COUNT = 50   # call types seen fewer times in training -> "OTHER"
MIN_PLACE_COUNT = 100      # places seen fewer times in training -> "Other place"
TRAIN_YEARS, VAL_YEAR, TEST_YEAR = (2022, 2023), 2024, 2025


def part_of_day(hour):
    if hour < 6:
        return "Night"
    if hour < 12:
        return "Morning"
    if hour < 18:
        return "Afternoon"
    return "Evening"


def clean(df, log):
    log(f"Raw: {len(df):,} rows x {df.shape[1]} columns")

    # --- tidy text: strip padding spaces, turn blanks into missing ---
    for c in TEXT_COLS:
        s = df[c].astype("string").str.strip()
        df[c] = s.mask(s.isin(["", "None", "nan"]))
    df["PlaceName"] = df["PlaceName"].str.replace(r"^in\s+", "", regex=True)  # "in MOTEL 6" -> "MOTEL 6"

    # --- remove rows ---
    df["PrimaryKey"] = df["PrimaryKey"].str.strip()
    for name, rule in [
        ("Priority 0 (no priority recorded, Jan-Jun 2022)", lambda d: d["Priority"] == 0),
        ("Priority 7 (only one call)", lambda d: d["Priority"] == 7),
        ("Missing InitialCaseType", lambda d: d["InitialCaseType"].isna()),
    ]:
        mask = rule(df)
        log(f"Removed {mask.sum():>6,} rows: {name}")
        df = df[~mask]

    # --- remove columns ---
    df = df.drop(columns=AFTER_CALL_COLS + OTHER_DROP_COLS)
    log(f"Removed {len(AFTER_CALL_COLS)} after-the-call columns: {AFTER_CALL_COLS}")
    log(f"Removed {len(OTHER_DROP_COLS)} other columns: {OTHER_DROP_COLS}")

    # --- fill missing values (keep the rows) ---
    for c in LOCATION_COLS:
        log(f"Filled {df[c].isna().sum():>6,} missing {c} with 'Unknown'")
        df[c] = df[c].fillna("Unknown")
    log(f"Filled {df['PlaceName'].isna().sum():>6,} missing PlaceName with 'No place name'")
    df["PlaceName"] = df["PlaceName"].fillna("No place name")

    # --- group rare values, using training years only so 2024/2025 don't leak in ---
    train = df["OccurrenceYear"].between(*TRAIN_YEARS)
    ct_counts = df.loc[train, "InitialCaseType"].value_counts()
    keep_types = sorted(ct_counts[ct_counts >= MIN_CALL_TYPE_COUNT].index)
    rare = ~df["InitialCaseType"].isin(keep_types)
    log(f"Grouped {rare.sum():,} calls of {df['InitialCaseType'].nunique() - len(keep_types)} rare "
        f"call types into 'OTHER' (kept {len(keep_types)} types)")
    df.loc[rare, "InitialCaseType"] = "OTHER"
    df.loc[rare, "InitialCaseTypeTrans"] = "Other (rare call type)"

    pl_counts = df.loc[train, "PlaceName"].value_counts()
    keep_places = sorted(p for p in pl_counts[pl_counts >= MIN_PLACE_COUNT].index if p != "No place name")
    rare = ~df["PlaceName"].isin(keep_places + ["No place name"])
    log(f"Grouped {rare.sum():,} calls at rare places into 'Other place' (kept {len(keep_places)} places)")
    df.loc[rare, "PlaceName"] = "Other place"

    # --- new feature ---
    df["PartOfDay"] = df["OccurrenceHour"].map(part_of_day)

    df["Priority"] = df["Priority"].astype(int)
    df = df.sort_values("OccurrenceDatetime").reset_index(drop=True)
    log(f"Clean: {len(df):,} rows x {df.shape[1]} columns")
    log(f"Columns: {list(df.columns)}")

    categories = {
        "InitialCaseType": (df[["InitialCaseType", "InitialCaseTypeTrans", "InitialCaseTypeGroup"]]
                            .drop_duplicates("InitialCaseType").sort_values("InitialCaseType")
                            .to_dict("records")),
        "PlaceName": keep_places + ["Other place", "No place name"],
        **{c: sorted(df[c].unique().tolist()) for c in
           LOCATION_COLS + ["CallReceivedType", "CallReceivedGroup", "OccurrenceWeekday", "PartOfDay"]},
    }
    return df, categories


def main():
    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    df, categories = clean(pd.read_parquet(RAW), log)

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "calls_clean.parquet", index=False)
    splits = {
        "train": df[df["OccurrenceYear"].between(*TRAIN_YEARS)],
        "val": df[df["OccurrenceYear"] == VAL_YEAR],
        "test": df[df["OccurrenceYear"] == TEST_YEAR],
    }
    log("")
    for name, part in splits.items():
        part.to_parquet(OUT / f"{name}.parquet", index=False)
        years = f"{part['OccurrenceYear'].min()}-{part['OccurrenceYear'].max()}"
        log(f"{name:5s} {years}: {len(part):>7,} rows")
    (OUT / "categories.json").write_text(json.dumps(categories, indent=2))

    log("\nPriority share by split (%):")
    log(pd.DataFrame({n: p["Priority"].value_counts(normalize=True).mul(100).round(1)
                      for n, p in splits.items()}).sort_index().to_string())

    Path("reports").mkdir(exist_ok=True)
    Path("reports/clean_summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
