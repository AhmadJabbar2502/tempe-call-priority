"""Monitoring dashboard: model quality, prediction trends and data drift."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEMO_PATH, LOG_PATH, load_info, load_model, load_reference,
                    missing_features, prepare)

info = load_info()
ref = load_reference()
test = info["test_2025"]
LABELS = {"InitialCaseTypeGroup": "Call type group", "CallReceivedType": "How received",
          "ReportDistrict": "District", "Zone": "Zone", "PartOfDay": "Part of day",
          "OccurrenceWeekday": "Weekday", "OccurrenceHour": "Hour"}
PSI_WATCH, PSI_ALERT = 0.10, 0.25
MIN_DRIFT_CALLS = 500  # PSI on a handful of calls is noise, not drift


@st.cache_data
def load_demo():
    """The held-out 2025 calls, already scored by the model (src/make_monitoring_sample.py)."""
    return pd.read_parquet(DEMO_PATH)


def shares(cur: pd.Series) -> pd.Series:
    """Share of each value, keyed as text like the reference profile. Counting first and
    converting only the labels to text keeps memory low on 100k+ calls."""
    out = cur.value_counts(normalize=True)
    out.index = out.index.astype(str)
    return out.groupby(level=0).sum()  # 14 and "14" are the same value


def psi(ref_share: dict, cur: pd.Series) -> float:
    """Population stability index between the training mix and the current mix."""
    cur_share = shares(cur).to_dict()
    keys = set(ref_share) | set(cur_share)
    r = np.array([ref_share.get(k, 0) for k in keys]) + 1e-4
    c = np.array([cur_share.get(k, 0) for k in keys]) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))


def status(v: float) -> str:
    return "Drift" if v >= PSI_ALERT else ("Watch" if v >= PSI_WATCH else "Stable")


def share_compare(ref_share: dict, cur: pd.Series, top: int = 12) -> pd.DataFrame:
    cur_share = shares(cur)
    frame = pd.DataFrame({"Training": pd.Series(ref_share), "Current": cur_share}).fillna(0)
    frame = frame.sort_values("Training", ascending=False).head(top)
    return frame.reset_index(names="Value").melt("Value", var_name="Data", value_name="Share")


st.title("Monitoring dashboard")

# ------------------------------------------------------------ model on test
st.subheader("1. How the model scored on held-out 2025 calls")
lr, bl = test["logistic_regression"], test["baseline"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Accuracy", f"{lr['accuracy']:.1%}", f"{lr['accuracy'] - bl['accuracy']:+.1%} vs baseline",
          help="Share of 2025 calls where the suggestion equals the assigned priority. The baseline "
               "always suggests the most common priority for the call type.")
k2.metric("Balanced accuracy", f"{lr['balanced_accuracy']:.3f}",
          f"{lr['balanced_accuracy'] - bl['balanced_accuracy']:+.3f} vs baseline",
          help="Average of the share right for each priority, so rare priorities count as much "
               "as common ones.")
k3.metric("P1 calls missed", f"{lr['p1_missed']}",
          f"{lr['p1_missed'] - bl['p1_missed']:+d} vs baseline", delta_color="inverse",
          help="Priority-1 (most urgent) calls that got a different suggestion. Lower is better.")
k4.metric("Ranked too low", f"{lr['downgrades']:,}",
          f"{lr['downgrades'] - bl['downgrades']:+,} vs baseline", delta_color="inverse",
          help="Calls where the suggestion is less urgent than the assigned priority, the "
               "riskier kind of mistake. Lower is better.")

recall = pd.DataFrame([
    {"Priority": str(p), "Model": name, "Recall": res[f"recall_p{p}"]}
    for p in info["classes"]
    for name, res in [("Logistic regression", lr), ("Baseline", bl)]
])
st.altair_chart(
    alt.Chart(recall).mark_bar().encode(
        x=alt.X("Priority:N", title="Priority"),
        xOffset="Model:N",
        y=alt.Y("Recall:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Model:N", legend=alt.Legend(orient="top")),
        tooltip=["Priority", "Model", alt.Tooltip("Recall:Q", format=".1%")],
    ).properties(height=260, title="Share of each priority the model gets right (recall)"),
    use_container_width=True)
st.caption(f"Trained on {info['trained_on']}; {info['n_train']:,} calls. "
           "Priority 6 is rare (about 0.2% of calls), so it is almost never predicted.")

# ------------------------------------------------------------- current data
st.subheader("2. Calls the model has seen since")
DEMO = "2025 calls (built in)"
options = ([DEMO] if DEMO_PATH.exists() else []) + ["Prediction log", "Upload a file of newer calls"]
source = st.radio("Data to check", options, horizontal=True)
if source == DEMO:
    cur = load_demo().copy()  # copy: columns are added below
    st.caption(f"{len(cur):,} calls from 2025, the year the model never saw in training, "
               "replayed through the model as if it had been in use all year.")
elif source == "Prediction log":
    if not LOG_PATH.exists():
        st.info("No predictions logged yet. Use the Predict page, or run "
                "`python src/simulate_monitoring.py` to replay 2025 calls through the model.")
        st.stop()
    cur = pd.read_csv(LOG_PATH)
    st.caption(f"{len(cur):,} prediction{'s' if len(cur) != 1 else ''} logged by this app (the Predict page and uploaded files). "
               "The log starts empty whenever the app is redeployed.")
else:
    up = st.file_uploader("Calls file (CSV or Parquet)", type=["csv", "parquet"])
    if up is None:
        st.stop()
    cur = pd.read_parquet(up) if up.name.endswith(".parquet") else pd.read_csv(up)
    cur = prepare(cur)
    missing = missing_features(cur)
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        st.stop()
    cur["PredictedPriority"] = load_model().predict(cur[info["features"]])

if cur.empty:
    st.info("The log is empty.")
    st.stop()

if "OccurrenceDatetime" in cur and cur["OccurrenceDatetime"].notna().any():
    cur["When"] = pd.to_datetime(cur["OccurrenceDatetime"], errors="coerce")
else:
    cur["When"] = pd.to_datetime(cur["LoggedAt"], errors="coerce")
cur["Month"] = cur["When"].dt.to_period("M").dt.to_timestamp()

labeled = cur.dropna(subset=["Priority"]) if "Priority" in cur else cur.iloc[0:0]

# Alerts first, so problems are seen before the charts.
drift = []
enough = len(cur) >= MIN_DRIFT_CALLS
if ref and enough:
    for col, label in LABELS.items():
        if col in cur:
            v = psi(ref["feature_share"][col], cur[col])
            drift.append({"Input": label, "Column": col, "PSI": round(v, 3), "Status": status(v)})
    pv = psi(ref["priority_share"], cur["PredictedPriority"].astype(int))
    drift.append({"Input": "Predicted priority", "Column": "PredictedPriority",
                  "PSI": round(pv, 3), "Status": status(pv)})
drift = pd.DataFrame(drift)

alerts = []
if not drift.empty:
    for _, r in drift[drift["Status"] == "Drift"].iterrows():
        alerts.append(f"**{r['Input']}** has shifted from the training data (PSI {r['PSI']}).")
if len(labeled) >= 50:
    ba = balanced_accuracy_score(labeled["Priority"].astype(int),
                                 labeled["PredictedPriority"].astype(int))
    if ba < lr["balanced_accuracy"] - 0.05:
        alerts.append(f"**Balanced accuracy is {ba:.3f}**, more than 0.05 below the 2025 test "
                      f"score of {lr['balanced_accuracy']:.3f}.")
if not enough:
    st.info(f"Only {len(cur):,} call{'s' if len(cur) != 1 else ''} here. Drift is checked from {MIN_DRIFT_CALLS:,} calls "
            "on, since a few calls can't show a real change in the mix.")
elif alerts:
    st.error("Retraining check needed:\n\n- " + "\n- ".join(alerts))
else:
    st.success("No drift alerts: inputs and predictions look like the training data.")

c1, c2 = st.columns(2)
with c1:
    vol = cur.groupby("Month").size().reset_index(name="Calls")
    st.altair_chart(alt.Chart(vol).mark_line(point=True).encode(
        x=alt.X("Month:T", title=None), y=alt.Y("Calls:Q"),
        tooltip=[alt.Tooltip("Month:T", format="%b %Y"), "Calls"],
    ).properties(height=260, title="Calls per month"), use_container_width=True)
with c2:
    if ref:
        mix = share_compare(ref["priority_share"], cur["PredictedPriority"].astype(int))
        st.altair_chart(alt.Chart(mix).mark_bar().encode(
            x=alt.X("Value:N", title="Priority", sort=None), xOffset="Data:N",
            y=alt.Y("Share:Q", axis=alt.Axis(format="%")),
            color=alt.Color("Data:N", legend=alt.Legend(orient="top")),
            tooltip=["Value", "Data", alt.Tooltip("Share:Q", format=".1%")],
        ).properties(height=260, title="Predicted priority mix vs training"),
            use_container_width=True)

# ------------------------------------------------------------------ drift
st.subheader("3. Data drift")
if not ref:
    st.warning("No reference profile. Run `python src/make_reference.py`.")
elif not enough:
    st.info(f"Needs at least {MIN_DRIFT_CALLS:,} calls; this data has {len(cur):,}.")
else:
    st.caption(f"Compared with {ref['n_rows']:,} training calls ({', '.join(ref['source'])}). "
               f"PSI under {PSI_WATCH} = stable, {PSI_WATCH} to {PSI_ALERT} = watch, "
               f"{PSI_ALERT} or more = drift. PSI (population stability index) measures how much the "
               "mix of values, such as the share of calls per district, has moved away from "
               "the training data.")
    st.dataframe(drift.drop(columns="Column"), use_container_width=True, hide_index=True)
    pick = st.selectbox("Compare an input", [d for d in LABELS.values()
                                             if d in drift["Input"].tolist()])
    col = {v: k for k, v in LABELS.items()}[pick]
    comp = share_compare(ref["feature_share"][col], cur[col])
    st.altair_chart(alt.Chart(comp).mark_bar().encode(
        y=alt.Y("Value:N", title=None, sort=None), yOffset="Data:N",
        x=alt.X("Share:Q", axis=alt.Axis(format="%")),
        color=alt.Color("Data:N", legend=alt.Legend(orient="top")),
        tooltip=["Value", "Data", alt.Tooltip("Share:Q", format=".1%")],
    ).properties(height=320, title=f"{pick}: training vs current (top values)"),
        use_container_width=True)

# ------------------------------------------------------- accuracy over time
st.subheader("4. Accuracy on calls with a known priority")
if len(labeled) == 0:
    st.info("None of these calls has an assigned priority, so accuracy can't be measured. "
            "Upload or replay calls that include a `Priority` column.")
else:
    labeled = labeled.assign(y=labeled["Priority"].astype(int),
                             p=labeled["PredictedPriority"].astype(int))
    rows = []
    for month, g in labeled.groupby("Month"):
        if len(g) < 20:
            continue
        rows.append({"Month": month, "Calls": len(g),
                     "Accuracy": (g.y == g.p).mean(),
                     "Balanced accuracy": balanced_accuracy_score(g.y, g.p),
                     "Priority-1 recall": (((g.y == 1) & (g.p == 1)).sum() / (g.y == 1).sum()
                                           if (g.y == 1).sum() >= 5 else np.nan),
                     "Suggested less urgent": int((g.p > g.y).sum())})
    trend = pd.DataFrame(rows)
    a1, a2, a3 = st.columns(3)
    a1.metric("Accuracy", f"{(labeled.y == labeled.p).mean():.1%}")
    a2.metric("Balanced accuracy", f"{balanced_accuracy_score(labeled.y, labeled.p):.3f}")
    a3.metric("Priority-1 calls suggested less urgent",
              f"{int(((labeled.y == 1) & (labeled.p > 1)).sum()):,}")
    if not trend.empty:
        long = trend.melt("Month", ["Accuracy", "Balanced accuracy", "Priority-1 recall"],
                          var_name="Measure", value_name="Score")
        line = alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("Month:T", title=None),
            y=alt.Y("Score:Q", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
            color=alt.Color("Measure:N", legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("Month:T", format="%b %Y"), "Measure",
                     alt.Tooltip("Score:Q", format=".1%")])
        floor = alt.Chart(pd.DataFrame({"y": [lr["balanced_accuracy"] - 0.05]})).mark_rule(
            strokeDash=[4, 4], color="gray").encode(y="y:Q")
        st.altair_chart((line + floor).properties(
            height=300, title="Monthly scores (dashed line = alert level for balanced accuracy)"),
            use_container_width=True)
        st.dataframe(trend, use_container_width=True, hide_index=True,
                     column_config={"Month": st.column_config.DateColumn(format="MMM YYYY"),
                                    "Accuracy": st.column_config.NumberColumn(format="%.3f"),
                                    "Balanced accuracy": st.column_config.NumberColumn(format="%.3f"),
                                    "Priority-1 recall": st.column_config.NumberColumn(format="%.3f")})
