"""Predict page: one call through a form, or many calls from a file."""

import sys
from pathlib import Path

from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (SAMPLE_PATH, load_categories, load_info, load_model, load_reference,
                    log_predictions, missing_features, part_of_day, prepare)

TEMPE_TIME = timezone(timedelta(hours=-7))  # Arizona: UTC-7 all year (no daylight saving); server is UTC

model = load_model()
info = load_info()
cats = load_categories()
ref = load_reference() or {}
classes = [int(c) for c in model.classes_]

st.title("Tempe Police Call Priority")
st.caption("Suggests a call's priority (1 = most urgent, 9 = least) from what is known "
           "when the call comes in, based on how similar calls were prioritized in "
           "2022 to 2024. It supports review; the call-taker's decision stands.")

tab_one, tab_file = st.tabs(["One call", "A file of calls"])

# ---------------------------------------------------------------- one call
with tab_one:
    call_types = sorted(cats["InitialCaseType"],
                        key=lambda c: (c["InitialCaseTypeTrans"], c["InitialCaseType"]))
    zone_defaults = ref.get("zone_defaults", {})

    left, right = st.columns(2)
    with left:
        ct = st.selectbox("Initial call type", call_types,
                          format_func=lambda c: f'{c["InitialCaseTypeTrans"]} ({c["InitialCaseType"]})')
        received = st.selectbox("How the call came in", cats["CallReceivedType"],
                                index=cats["CallReceivedType"].index("911 System"))
        zone = st.selectbox("Zone", cats["Zone"],
                            index=cats["Zone"].index("14") if "14" in cats["Zone"] else 0)
    with right:
        now = datetime.now(TEMPE_TIME)
        day = st.date_input("Date of the call", now.date())
        clock = st.time_input("Time of the call", now.time().replace(second=0, microsecond=0))
        assigned = st.selectbox("Priority the call-taker assigned (optional)",
                                ["Not given"] + classes)

    d = zone_defaults.get(zone, {})

    def pick(label, col, default):
        options = cats[col]
        idx = options.index(default) if default in options else 0
        return st.selectbox(label, options, index=idx)

    with st.expander("Location details (pre-filled from the zone; change if known)"):
        c1, c2, c3 = st.columns(3)
        with c1:
            beat = pick("Report beat", "ReportBeat", d.get("ReportBeat", "Unknown"))
            district = pick("Report district", "ReportDistrict", d.get("ReportDistrict", "Unknown"))
        with c2:
            area = pick("Character area", "CharacterArea", d.get("CharacterArea", "Unknown"))
            postal = pick("ZIP code", "PostalCode", d.get("PostalCode", "Unknown"))
        with c3:
            place = pick("Place name", "PlaceName", "No place name")

    if st.button("Suggest priority", type="primary"):
        row = prepare(pd.DataFrame([{
            "InitialCaseType": ct["InitialCaseType"],
            "InitialCaseTypeGroup": ct["InitialCaseTypeGroup"],
            "CallReceivedType": received,
            "Zone": zone, "ReportBeat": beat, "ReportDistrict": district,
            "CharacterArea": area, "PostalCode": postal, "PlaceName": place,
            "OccurrenceWeekday": day.strftime("%A"),
            "PartOfDay": part_of_day(clock.hour),
            "OccurrenceHour": clock.hour, "OccurrenceMonth": day.month,
            "OccurrenceDatetime": datetime.combine(day, clock).isoformat(),
            "Priority": None if assigned == "Not given" else assigned,
        }]))
        pred = int(model.predict(row[info["features"]])[0])
        proba = model.predict_proba(row[info["features"]])[0]

        m1, m2 = st.columns([1, 2])
        with m1:
            st.metric("Suggested priority", pred)
            conf = proba.max()
            st.caption(f"Model confidence: {conf:.1%}" if conf < 0.995 else "Model confidence: over 99%")
            if assigned != "Not given":
                if assigned > pred:
                    st.warning(f"Assigned priority {assigned} is **less urgent** than the "
                               f"suggested {pred}. Worth a second look.")
                elif assigned < pred:
                    st.info(f"Assigned priority {assigned} is more urgent than the suggested {pred}.")
                else:
                    st.success("Assigned priority matches the suggestion.")
        with m2:
            chart = pd.DataFrame({"Priority": [str(c) for c in classes],
                                  "Probability": proba}).set_index("Priority")
            st.caption("How likely each priority is for a call like this")
            st.bar_chart(chart, height=220)

        # Why: how past calls of this type were prioritized
        hist = ref.get("call_type_priority", {}).get(ct["InitialCaseType"])
        if hist:
            share = {int(k): v for k, v in hist["share"].items()}
            top_p, top_s = max(share.items(), key=lambda kv: kv[1])
            parts = ", ".join(f"priority {k}: {v:.0%}" for k, v in
                              sorted(share.items(), key=lambda kv: -kv[1]) if v >= 0.01)
            msg = (f"**Why:** in 2022-2024 there were {hist['n']:,} *{ct['InitialCaseTypeTrans']}* "
                   f"calls ({parts}).")
            if top_s >= 0.9:
                msg += " The call type alone mostly decides the priority."
            else:
                msg += (" This call type is mixed, so how the call came in, the time and the place "
                        "matter more for this suggestion.")
            if pred != top_p:
                msg += (f" Here the model suggests {pred} rather than the usual {top_p}, "
                        "because of those other details.")
            st.info(msg)
        log_predictions(row, [pred], source="form")

# ------------------------------------------------------------- file of calls
with tab_file:
    st.write("Upload a CSV or Parquet file of calls with the columns in "
             "`models/model_info.json`. If it has a `Priority` column, the app compares "
             "the assigned priority with the suggestion and lists calls to review.")
    upload = st.file_uploader("Calls file", type=["csv", "parquet"])
    if SAMPLE_PATH.exists():
        s1, s2 = st.columns(2)
        s1.download_button("Download a sample file (1,000 calls from 2024)",
                           SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name, mime="text/csv")
        if s2.button("Or try it with the sample now"):
            st.session_state["use_sample"] = True
    if upload is not None:
        st.session_state["use_sample"] = False
    use_sample = upload is None and st.session_state.get("use_sample", False)
    if upload is not None or use_sample:
        name = upload.name if upload is not None else SAMPLE_PATH.name
        if upload is None:
            raw = pd.read_csv(SAMPLE_PATH)
        elif upload.name.endswith(".parquet"):
            raw = pd.read_parquet(upload)
        else:
            raw = pd.read_csv(upload)
        df = prepare(raw)
        missing = missing_features(df)
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            df["PredictedPriority"] = model.predict(df[info["features"]])
            st.success(f"Suggested a priority for {len(df):,} calls.")

            known = (df[df["Priority"].notna()] if "Priority" in df.columns
                     else df.iloc[0:0])  # rows with an assigned priority
            if len(known):
                y = known["Priority"].astype(int)
                p = known["PredictedPriority"].astype(int)
                review = known[y > p]
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Matches", f"{(y == p).mean():.1%}",
                          help="Share of calls where the suggestion equals the assigned priority.")
                k2.metric("Balanced accuracy", f"{balanced_accuracy_score(y, p):.3f}",
                          help="Average of the share right for each priority, so rare priorities "
                               "count as much as common ones.")
                k3.metric("To review", f"{len(review):,}",
                          help="Calls whose assigned priority is less urgent than the suggestion.")
                k4.metric("Of those, P1", f"{(review['PredictedPriority'] == 1).sum():,}",
                          help="Calls to review where the suggestion is priority 1 (most urgent).")
                st.subheader("Calls to review")
                st.caption("Assigned priority is less urgent than the suggestion, most urgent suggestions first.")
                show = ["OccurrenceDatetime", "InitialCaseType", "CallReceivedType", "Zone",
                        "Priority", "PredictedPriority"]
                st.dataframe(review.sort_values("PredictedPriority")[[c for c in show if c in review]],
                             use_container_width=True, hide_index=True)

            st.subheader("All calls")
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button("Download results (CSV)", df.to_csv(index=False),
                               "priority_suggestions.csv")
            if st.button("Add these calls to the monitoring log"):
                log_predictions(df, df["PredictedPriority"].tolist(), source=f"file:{name}")
                st.toast(f"Logged {len(df):,} calls.")
