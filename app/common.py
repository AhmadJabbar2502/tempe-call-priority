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

# ---------------------------------------------------------------- look and feel
BLUE, ORANGE, TEAL, GREY = "#257de0", "#f47230", "#1f9e89", "#9aa4b2"
# 1 = most urgent ... 9 = least urgent
PRIORITY_COLORS = {1: "#c8352e", 2: "#f47230", 3: "#e0a526", 4: "#257de0",
                   5: "#1f9e89", 6: "#7d8794", 9: "#9aa4b2"}

CSS = """
<style>
  .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }
  h1 { font-size: 2rem !important; font-weight: 700 !important; padding-bottom: .1rem !important; }
  h2, h3 { font-weight: 650 !important; }
  .page-sub { color: #5b6573; font-size: 1.02rem; line-height: 1.6; margin: .7rem 0 1.6rem 0; max-width: 820px; }
  .section { font-size: 1.15rem; font-weight: 650; margin: 1.6rem 0 .2rem 0; }
  .section-note { color: #5b6573; font-size: .9rem; margin-bottom: .6rem; }
  [data-testid="stMetricValue"] { font-size: 1.7rem; }
  [data-testid="stMetricLabel"] p { font-size: .85rem; color: #5b6573; }
  [data-testid="stSidebarNav"] a span { font-size: .98rem; }
  .side-brand { font-weight: 700; font-size: 1.05rem; margin-top: .6rem; }
  .side-note { color: #5b6573; font-size: .85rem; margin-top: .2rem; }
  .badge { display: inline-flex; align-items: center; justify-content: center;
           width: 84px; height: 84px; border-radius: 18px; color: white;
           font-size: 2.6rem; font-weight: 700; }
  .card-title { font-weight: 650; margin-bottom: .25rem; }
  .muted { color: #5b6573; font-size: .92rem; }
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str):
    st.title(title)
    st.markdown(f"<div class='page-sub'>{subtitle}</div>", unsafe_allow_html=True)


def section(title: str, note: str = ""):
    st.markdown(f"<div class='section'>{title}</div>", unsafe_allow_html=True)
    if note:
        st.markdown(f"<div class='section-note'>{note}</div>", unsafe_allow_html=True)


def kpi(col, label, value, delta=None, help=None, delta_color="normal"):
    """A metric in a bordered card. Fixed height so a row of cards lines up even when
    only some of them have a change line."""
    with col.container(border=True, height=128):
        st.metric(label, value, delta, help=help, delta_color=delta_color)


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
