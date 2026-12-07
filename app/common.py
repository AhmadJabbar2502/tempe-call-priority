"""Shared helpers for the Streamlit pages: loading the model, preparing inputs, logging."""

import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "logistic_regression.pkl"
INFO_PATH = ROOT / "models" / "model_info.json"
REFERENCE_PATH = ROOT / "models" / "reference_profile.json"
CATEGORIES_PATH = ROOT / "data" / "sample" / "categories.json"
LOG_PATH = ROOT / "logs" / "predictions.csv"
SAMPLE_PATH = ROOT / "data" / "sample" / "sample_calls_2024.csv"
DEMO_PATH = ROOT / "data" / "sample" / "monitoring_2025.parquet"  # src/make_monitoring_sample.py

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_info():
    return json.loads(INFO_PATH.read_text())


@st.cache_data
def load_categories():
    return json.loads(CATEGORIES_PATH.read_text())


@st.cache_data
def load_reference():
    return json.loads(REFERENCE_PATH.read_text()) if REFERENCE_PATH.exists() else None


def part_of_day(hour: int) -> str:
    if hour < 6:
        return "Night"
    if hour < 12:
        return "Morning"
    if hour < 18:
        return "Afternoon"
    return "Evening"


def received_group(received_type: str) -> str:
    ref = load_reference() or {}
    known = ref.get("received_group", {})
    if received_type in known:
        return known[received_type]
    return "Officer Initiated" if "Officer Initiated" in received_type else "Community Generated"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Fill derivable columns and make every categorical column text, as the model needs."""
    info = load_info()
    df = df.copy()
    if "InitialCaseTypeGroup" not in df.columns and "InitialCaseType" in df.columns:
        groups = {c["InitialCaseType"]: c["InitialCaseTypeGroup"]
                  for c in load_categories()["InitialCaseType"]}
        df["InitialCaseTypeGroup"] = df["InitialCaseType"].astype(str).map(groups).fillna("Other")
    if "CallReceivedGroup" not in df.columns and "CallReceivedType" in df.columns:
        df["CallReceivedGroup"] = df["CallReceivedType"].astype(str).map(received_group)
    if "PartOfDay" not in df.columns and "OccurrenceHour" in df.columns:
        df["PartOfDay"] = df["OccurrenceHour"].astype(int).map(part_of_day)
    cat = info["feature_types"]["categorical"]
    present = [c for c in cat if c in df.columns]
    df[present] = df[present].astype(str)
    return df


def missing_features(df: pd.DataFrame) -> list:
    return [c for c in load_info()["features"] if c not in df.columns]


def log_predictions(df: pd.DataFrame, preds, source: str) -> None:
    """Append inputs, predictions and (if known) the assigned priority for monitoring."""
    cols = (load_info()["features"]
            + ["OccurrenceDatetime", "Priority", "PredictedPriority", "Source", "LoggedAt"])
    out = df.copy()
    out["PredictedPriority"] = preds
    out["Source"] = source
    out["LoggedAt"] = datetime.now().isoformat(timespec="seconds")
    out = out.reindex(columns=cols)  # same columns every time; unknown ones stay blank
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(LOG_PATH, mode="a", index=False, header=not LOG_PATH.exists())
