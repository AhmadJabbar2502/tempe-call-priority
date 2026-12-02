"""Sanity checks on the raw Tempe calls data (step 3 of the plan).

Usage: python src/sanity_check.py [data/raw/calls.parquet]
Prints a report and writes it to reports/sanity_check.txt.
"""

import sys
from io import StringIO
from pathlib import Path

import pandas as pd

# Columns named in the proposal (section 4)
PROPOSAL_COLS = [
    "PrimaryKey", "OccurrenceDatetime", "OccurrenceYear", "OccurrenceMonth", "OccurrenceHour",
    "OccurrenceWeek", "OccurrenceWeekday", "OccurrenceDatePart",
    "InitialCaseType", "InitialCaseTypeTrans", "InitialCaseTypeGroup",
    "Zone", "Grid", "ReportBeat", "ReportDistrict", "CharacterArea", "PostalCode",
    "CensusTractID", "Latitude", "Longitude",
    "HowReceived", "CallReceivedType", "CallReceivedGroup", "Priority",
]
# Known only after dispatch / after the call closes -> must never be features
LEAKY_COLS = [
    "FinalCaseType", "FinalCaseTypeTrans", "FinalCaseTypeGroup", "CaseStatus", "ClearedBy",
    "ClearedByTrans", "ReportFlag", "UnitID1", "UnitID2", "UnitID3", "CallType", "CallCategory",
    "CreatedOn", "LastEditedOn",
]


def report(df):
    out = StringIO()
    p = lambda *a: print(*a, file=out)  # noqa: E731

    p(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
    p(f"Duplicate PrimaryKey: {df['PrimaryKey'].duplicated().sum():,}")
    p(f"Date range: {df['OccurrenceDatetime'].min()} -> {df['OccurrenceDatetime'].max()}")

    p("\n== Rows per year ==")
    p(df["OccurrenceYear"].value_counts().sort_index().to_string())

    p("\n== Priority by year (counts) ==")
    p(pd.crosstab(df["Priority"], df["OccurrenceYear"], margins=True).to_string())

    p("\n== Priority 0 by year-month (0 = no priority recorded) ==")
    zero = df[df["Priority"] == 0]
    p(zero.groupby(["OccurrenceYear", "OccurrenceMonth"]).size().to_string() if len(zero) else "none")

    p("\n== Priority share, excluding 0 (%) ==")
    p((df.loc[df["Priority"] > 0, "Priority"].value_counts(normalize=True).sort_index() * 100)
      .round(2).to_string())

    p("\n== Proposal columns present? ==")
    missing = [c for c in PROPOSAL_COLS if c not in df.columns]
    p("all present" if not missing else f"MISSING: {missing}")
    p(f"Columns not in proposal: {sorted(set(df.columns) - set(PROPOSAL_COLS))}")
    p(f"Post-dispatch (leaky) columns to exclude from features: {[c for c in LEAKY_COLS if c in df]}")

    p("\n== Null / blank rate per proposal column (%) ==")
    cols = [c for c in PROPOSAL_COLS if c in df.columns]
    blank = df[cols].apply(lambda s: s.isna() | s.astype(str).str.strip().isin(["", "None", "nan"]))
    p((blank.mean() * 100).round(2).sort_values(ascending=False).to_string())

    p("\n== Cardinality of categorical features ==")
    for c in ["InitialCaseType", "InitialCaseTypeTrans", "InitialCaseTypeGroup", "HowReceived",
              "CallReceivedType", "CallReceivedGroup", "Zone", "Grid", "ReportBeat",
              "ReportDistrict", "CharacterArea", "PostalCode", "CensusTractID",
              "OccurrenceDatePart", "OccurrenceWeekday"]:
        if c in df:
            p(f"  {c:22s} {df[c].nunique():5d}")

    p("\n== How received (CallReceivedGroup / HowReceived) ==")
    p(df["CallReceivedGroup"].value_counts(dropna=False).to_string())
    p(df["HowReceived"].value_counts(dropna=False).head(15).to_string())

    p("\n== Quick baseline preview: majority priority per InitialCaseType ==")
    lab = df[df["Priority"] > 0]
    tr, va = lab[lab["OccurrenceYear"] <= 2023], lab[lab["OccurrenceYear"] == 2024]
    maj = tr.groupby("InitialCaseType")["Priority"].agg(lambda s: s.mode().iat[0])
    pred = va["InitialCaseType"].map(maj).fillna(tr["Priority"].mode().iat[0])
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    p(f"  train 2022-23 -> validate 2024: accuracy {accuracy_score(va['Priority'], pred):.3f}, "
      f"balanced accuracy {balanced_accuracy_score(va['Priority'], pred):.3f}")
    p(f"  always-predict-{int(tr['Priority'].mode().iat[0])}: balanced accuracy "
      f"{balanced_accuracy_score(va['Priority'], [tr['Priority'].mode().iat[0]] * len(va)):.3f}")
    return out.getvalue()


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/calls.parquet"
    text = report(pd.read_parquet(path))
    print(text)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/sanity_check.txt").write_text(text)


if __name__ == "__main__":
    main()
