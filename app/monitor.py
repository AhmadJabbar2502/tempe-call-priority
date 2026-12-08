"""Monitoring dashboard: is the model still fit for the calls coming in?

Health summary at the top, then tabs: data drift, accuracy over time, and the model's
held-out 2025 test results.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BLUE, DEMO_PATH, GREY, LOG_PATH, ORANGE, TEAL, kpi, load_categories,
                    load_info, load_model,
                    load_reference, missing_features, page_header, prepare, section)

info = load_info()
ref = load_reference()
test = info["test_2025"]
lr, bl = test["logistic_regression"], test["baseline"]
LABELS = {"InitialCaseTypeGroup": "Call type group", "CallReceivedType": "How received",
          "ReportDistrict": "District", "Zone": "Zone", "PartOfDay": "Part of day",
          "OccurrenceWeekday": "Weekday", "OccurrenceHour": "Hour"}
PSI_WATCH, PSI_ALERT = 0.10, 0.25
MIN_DRIFT_CALLS = 500  # PSI on a handful of calls is noise, not drift
LATEST_N = 200        # rows in the Latest calls table
ALERT_DROP = 0.05      # alert when balanced accuracy falls this far below the 2025 test score
TWO = alt.Scale(range=[GREY, BLUE])  # training vs current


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
    frame = pd.DataFrame({"Training": pd.Series(ref_share), "Current": shares(cur)}).fillna(0)
    frame = frame.sort_values("Training", ascending=False).head(top)
    return frame.reset_index(names="Value").melt("Value", var_name="Data", value_name="Share")


def chart_title(text):
    st.markdown(f"<div class='card-title'>{text}</div>", unsafe_allow_html=True)


def paired_bars(df, horizontal=False, height=280):
    color = alt.Color("Data:N", scale=TWO, sort=["Training", "Current"],
                      legend=alt.Legend(orient="top", title=None))
    tip = ["Value", "Data", alt.Tooltip("Share:Q", format=".1%")]
    if horizontal:
        enc = dict(y=alt.Y("Value:N", title=None, sort=None, axis=alt.Axis(labelLimit=220)), yOffset=alt.YOffset("Data:N", sort=["Training", "Current"]),
                   x=alt.X("Share:Q", axis=alt.Axis(format="%"), title=None))
    else:
        enc = dict(x=alt.X("Value:N", title="Priority", sort=None, axis=alt.Axis(labelAngle=0)),
                   xOffset=alt.XOffset("Data:N", sort=["Training", "Current"]),
                   y=alt.Y("Share:Q", axis=alt.Axis(format="%"), title=None))
    return alt.Chart(df).mark_bar(cornerRadius=2).encode(
        **enc, color=color, tooltip=tip).properties(
        height=height, padding={"left": 130 if horizontal else 5, "top": 5, "right": 5, "bottom": 5})


page_header(
    "Monitoring dashboard",
    "Is the model still fit for the calls coming in? It checks whether new calls look like the "
    "training data (data drift) and, when the assigned priority is known, how often the "
    "suggestion matches it.",
)

# ------------------------------------------------------------- data to check
DEMO, LOGGED, UPLOAD = "2025 calls (built in)", "Calls entered in this app", "Upload a file"
EXPLAIN = {
    DEMO: "All 134,461 calls from 2025, a year the model never saw in training, run through the "
          "model as if it had been in use all year. Their real priorities are known, so accuracy "
          "can be checked too.",
    LOGGED: "Every call someone checked on the Predict priority page, plus files added there with "
            "\"Add to the monitoring log\". It fills up as people use the app and starts empty "
            "when the app is redeployed.",
    UPLOAD: "A CSV or Parquet file of newer calls, with the same columns as the sample file on "
            "the Predict priority page.",
}
options = ([DEMO] if DEMO_PATH.exists() else []) + [LOGGED, UPLOAD]
source = st.radio("Data to check", options, horizontal=True)
st.caption(EXPLAIN[source])
if source == DEMO:
    cur = load_demo().copy()  # copy: columns are added below
elif source == LOGGED:
    if not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0:
        st.info("No calls entered yet. Check a call on the **Predict priority** page and it "
                "will show up here.")
        st.stop()
    cur = pd.read_csv(LOG_PATH)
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
    cur["When"] = pd.to_datetime(cur["OccurrenceDatetime"], errors="coerce", format="mixed")  # app: ISO "T", files: space
else:
    cur["When"] = pd.to_datetime(cur["LoggedAt"], errors="coerce", format="mixed")
cur["Month"] = cur["When"].dt.to_period("M").dt.to_timestamp()
labeled = cur.dropna(subset=["Priority"]) if "Priority" in cur else cur.iloc[0:0]
labeled = labeled.assign(y=labeled["Priority"].astype(int), p=labeled["PredictedPriority"].astype(int))

# ------------------------------------------------------------- health checks
enough = len(cur) >= MIN_DRIFT_CALLS
drift = []
if ref and enough:
    for col, label in LABELS.items():
        if col in cur:
            v = psi(ref["feature_share"][col], cur[col])
            drift.append({"Input": label, "Column": col, "PSI": round(v, 3), "Status": status(v)})
    pv = psi(ref["priority_share"], cur["PredictedPriority"].astype(int))
    drift.append({"Input": "Predicted priority", "Column": "PredictedPriority",
                  "PSI": round(pv, 3), "Status": status(pv)})
drift = pd.DataFrame(drift, columns=["Input", "Column", "PSI", "Status"])

ba = (balanced_accuracy_score(labeled.y, labeled.p) if len(labeled) >= 50 else None)  # alert only
alerts = [f"**{r.Input}** has shifted from the training data (PSI {r.PSI})."
          for r in drift[drift["Status"] == "Drift"].itertuples()]
if ba is not None and ba < lr["balanced_accuracy"] - ALERT_DROP:
    alerts.append(f"**Balanced accuracy is {ba:.3f}**, more than {ALERT_DROP} below the 2025 "
                  f"test score of {lr['balanced_accuracy']:.3f}.")

months = cur["Month"].dropna()
if not len(months):
    span = "unknown dates"
elif months.min() == months.max():
    span = f"{months.min():%b %Y}"
else:
    span = f"{months.min():%b %Y} to {months.max():%b %Y}"
if not enough:
    st.info(f"Only {len(cur):,} call{'s' if len(cur) != 1 else ''} here ({span}). Drift is "
            f"checked from {MIN_DRIFT_CALLS:,} calls on, since a few calls can't show a real "
            "change in the mix.")
elif alerts:
    st.error("**Retraining check needed**\n\n- " + "\n- ".join(alerts))
else:
    st.success(f"**Healthy.** {len(cur):,} calls from {span}: inputs and predictions look "
               "like the training data, and accuracy is holding.")

def scores(y, pred):
    """The four headline numbers for one set of suggestions (pred) against the truth (y)."""
    y, pred = np.asarray(y), np.asarray(pred)
    return {"accuracy": float((y == pred).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "p1_missed": int(((y == 1) & (pred != 1)).sum()),
            "downgrades": int((pred > y).sum())}  # higher number = less urgent


def baseline_pred(df):
    """Most common priority for each call type in training (the baseline the model is compared with)."""
    top = {ct: int(max(h["share"], key=h["share"].get))
           for ct, h in (ref or {}).get("call_type_priority", {}).items()}
    fallback = int(max(ref["priority_share"], key=ref["priority_share"].get)) if ref else 2
    return df["InitialCaseType"].astype(str).map(top).fillna(fallback).astype(int)


MIN_SCORED = 30  # fewer calls with a known priority than this: scores would be noise


def vs_baseline(diff, fmt):
    """Change vs the baseline as card text; no arrow when there is no change."""
    return None if round(diff, 6) == 0 else f"{diff:{fmt}} vs baseline"


if len(labeled) >= MIN_SCORED and ref and "call_type_priority" in ref:
    m, b = scores(labeled.y, labeled.p), scores(labeled.y, baseline_pred(labeled))
    where = f"on these {len(labeled):,} calls"
    note = None
else:  # too few calls with an assigned priority: show the 2025 test results instead
    m, b = lr, bl
    where = "on the 2025 test calls"
    note = (f"Only {len(labeled):,} of these calls {'has' if len(labeled) == 1 else 'have'} an "
            f"assigned priority to compare with; scores need at least {MIN_SCORED}. The cards "
            "show the model's 2025 test results until then.")
k1, k2, k3, k4 = st.columns(4)
kpi(k1, "Accuracy", f"{m['accuracy']:.1%}", vs_baseline(m['accuracy'] - b['accuracy'], "+.1%"),
    help=f"Share of calls where the suggestion equals the assigned priority, {where}. The "
         "baseline always suggests the most common priority for the call type.")
kpi(k2, "Balanced accuracy", f"{m['balanced_accuracy']:.3f}",
    vs_baseline(m['balanced_accuracy'] - b['balanced_accuracy'], "+.3f"),
    help=f"Average of the share right for each priority, so rare priorities count as much as "
         f"common ones ({where}). Alert if it falls more than {ALERT_DROP} below the 2025 test "
         f"score of {lr['balanced_accuracy']:.3f}.")
kpi(k3, "P1 calls missed", f"{m['p1_missed']:,}", vs_baseline(m['p1_missed'] - b['p1_missed'], "+,"),
    delta_color="inverse",
    help=f"Priority-1 (most urgent) calls that got a different suggestion, {where}. Lower is better.")
kpi(k4, "Ranked too low", f"{m['downgrades']:,}", vs_baseline(m['downgrades'] - b['downgrades'], "+,"),
    delta_color="inverse",
    help=f"Calls where the suggestion is less urgent than the assigned priority, {where}. "
         "Lower is better.")
if note:
    st.caption(note)

tab_calls, tab_drift, tab_acc, tab_prio = st.tabs(
    ["Latest calls", "Data drift", "Accuracy over time", "By priority"])

# ------------------------------------------------------------ latest calls
with tab_calls:
    names = {c["InitialCaseType"]: c["InitialCaseTypeTrans"] for c in load_categories()["InitialCaseType"]}
    latest = cur.sort_values("When", ascending=False).head(LATEST_N)
    view = pd.DataFrame({
        "When": latest["When"],
        "Call type": latest["InitialCaseType"].astype(str).map(names).fillna(latest["InitialCaseType"].astype(str)),
        "How received": latest["CallReceivedType"].astype(str),
        "Zone": latest["Zone"].astype(str),
        "Assigned": latest["Priority"] if "Priority" in latest else None,
        "Suggested": latest["PredictedPriority"].astype(int),
    })
    view["Assigned is"] = np.where(view["Assigned"].isna(), "",
                                   np.where(view["Assigned"] > view["Suggested"], "Less urgent",
                                            np.where(view["Assigned"] < view["Suggested"], "More urgent", "Same")))
    shown = f"the latest {len(view):,} of {len(cur):,}" if len(cur) > LATEST_N else f"all {len(cur):,}"
    st.markdown(f"<div class='section-note'>Showing {shown} calls, newest call time first. "
                "<i>Assigned is</i> compares the call-taker's priority with the suggestion.</div>",
                unsafe_allow_html=True)
    st.dataframe(view, use_container_width=True, hide_index=True,
                 column_config={"When": st.column_config.DatetimeColumn(format="MMM D, YYYY HH:mm"),
                                "Assigned": st.column_config.NumberColumn(format="%d")})


# ------------------------------------------------------------------ drift
with tab_drift:
    if not ref:
        st.warning("No reference profile. Run `python src/make_reference.py`.")
    elif not enough:
        st.info(f"Needs at least {MIN_DRIFT_CALLS:,} calls; this data has {len(cur):,}.")
    else:
        st.markdown(
            f"<div class='section-note'>Each input's mix is compared with the {ref['n_rows']:,} "
            "training calls. PSI (population stability index) measures how far the mix has "
            f"moved: under {PSI_WATCH} stable, {PSI_WATCH} to {PSI_ALERT} watch, "
            f"{PSI_ALERT} or more drift.</div>", unsafe_allow_html=True)
        left, right = st.columns([1, 1], gap="large")
        with left:
            st.dataframe(
                drift.drop(columns="Column"), use_container_width=True, hide_index=True,
                height=36 * (len(drift) + 1) + 3,
                column_config={"PSI": st.column_config.ProgressColumn(
                    "PSI", format="%.3f", min_value=0, max_value=PSI_ALERT)})
            pick = st.selectbox("Compare an input with training",
                                [d for d in LABELS.values() if d in drift["Input"].tolist()])
        with right:
            col = {v: k for k, v in LABELS.items()}[pick]
            chart_title(f"{pick}: share of calls, training vs current")
            st.altair_chart(paired_bars(share_compare(ref["feature_share"][col], cur[col]),
                                        horizontal=True, height=330),
                            use_container_width=True)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            vol = cur.groupby("Month").size().reset_index(name="Calls")
            chart_title("Calls per month")
            st.altair_chart(alt.Chart(vol).mark_line(
                point=True, color=BLUE).encode(
                x=alt.X("Month:T", title=None, axis=alt.Axis(format="%b %y")),
                y=alt.Y("Calls:Q", title=None, scale=alt.Scale(zero=True)),
                tooltip=[alt.Tooltip("Month:T", format="%b %Y"), alt.Tooltip("Calls:Q", format=",")],
            ).properties(height=260), use_container_width=True)
        with c2:
            mix = share_compare(ref["priority_share"], cur["PredictedPriority"].astype(int))
            mix["Value"] = mix["Value"].astype(int)
            mix = mix.sort_values("Value").astype({"Value": str})
            chart_title("Suggested priorities vs training")
            st.altair_chart(paired_bars(mix, height=260),
                            use_container_width=True)

# ------------------------------------------------------- accuracy over time
with tab_acc:
    if len(labeled) == 0:
        st.info("None of these calls has an assigned priority, so accuracy can't be measured. "
                "Choose the 2025 calls, or upload calls that include a `Priority` column.")
    else:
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
        if trend.empty:
            st.info("Not enough calls per month (20 or more) to show a trend.")
        else:
            st.markdown("<div class='section-note'>Monthly scores on calls with a known priority. "
                        "The dashed line is the alert level for balanced accuracy.</div>",
                        unsafe_allow_html=True)
            measures = ["Accuracy", "Priority-1 recall", "Balanced accuracy"]
            long = trend.melt("Month", measures, var_name="Measure", value_name="Score")
            line = alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("Month:T", title=None, axis=alt.Axis(format="%b %y")),
                y=alt.Y("Score:Q", title=None, axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0.7, 1])),
                color=alt.Color("Measure:N", sort=measures,
                                scale=alt.Scale(domain=measures, range=[BLUE, TEAL, ORANGE]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("Month:T", format="%b %Y"), "Measure",
                         alt.Tooltip("Score:Q", format=".1%")])
            floor = alt.Chart(pd.DataFrame({"y": [lr["balanced_accuracy"] - ALERT_DROP]})).mark_rule(
                strokeDash=[5, 4], color=GREY).encode(y="y:Q")
            st.altair_chart((line + floor).properties(height=320), use_container_width=True)
            with st.expander("Monthly numbers"):
                st.dataframe(trend, use_container_width=True, hide_index=True,
                             column_config={"Month": st.column_config.DateColumn(format="MMM YYYY"),
                                            "Accuracy": st.column_config.NumberColumn(format="%.3f"),
                                            "Balanced accuracy": st.column_config.NumberColumn(format="%.3f"),
                                            "Priority-1 recall": st.column_config.NumberColumn(format="%.3f")})

# ------------------------------------------------------------ by priority
with tab_prio:
    if m is lr:
        y_true = None
        rec_m = {c: lr[f"recall_p{c}"] for c in info["classes"]}
        rec_b = {c: bl[f"recall_p{c}"] for c in info["classes"]}
        note_txt = ("On the 2025 test calls (the selected calls don't have enough assigned "
                    "priorities to score yet).")
    else:
        y_true = labeled.y.to_numpy()
        base = baseline_pred(labeled).to_numpy()
        def rec(pred):
            return {c: (float(((y_true == c) & (pred == c)).sum() / (y_true == c).sum())
                        if (y_true == c).sum() else np.nan) for c in info["classes"]}
        rec_m, rec_b = rec(labeled.p.to_numpy()), rec(base)
        note_txt = f"On the {len(labeled):,} selected calls that have an assigned priority."
    st.markdown(f"<div class='section-note'>For each priority, the share of calls that got that "
                f"priority as their suggestion (recall), model next to baseline. {note_txt}</div>",
                unsafe_allow_html=True)
    recall = pd.DataFrame([
        {"Priority": str(c), "Model": name, "Recall": r[c]}
        for c in info["classes"]
        for name, r in [("Baseline", rec_b), ("Logistic regression", rec_m)]
    ]).dropna()
    st.altair_chart(alt.Chart(recall).mark_bar(cornerRadius=2).encode(
        x=alt.X("Priority:N", axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Model:N", sort=["Baseline", "Logistic regression"]),
        y=alt.Y("Recall:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Model:N", scale=alt.Scale(domain=["Baseline", "Logistic regression"],
                                                   range=[GREY, BLUE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Priority", "Model", alt.Tooltip("Recall:Q", format=".1%")],
    ).properties(height=300), use_container_width=True)
    st.caption("Priority 6 is rare (about 0.2% of calls), so it is almost never suggested.")
