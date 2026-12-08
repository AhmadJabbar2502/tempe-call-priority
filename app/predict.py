"""Predict page: one call through a form, or many calls from a file."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (PRIORITY_COLORS, SAMPLE_PATH, kpi, load_categories, load_info, load_model,
                    load_reference, log_predictions, missing_features, page_header,
                    part_of_day, prepare, section)

TEMPE_TIME = timezone(timedelta(hours=-7))  # Arizona: UTC-7 all year (no daylight saving); server is UTC

model = load_model()
info = load_info()
cats = load_categories()
ref = load_reference() or {}
classes = [int(c) for c in model.classes_]

page_header(
    "Predict priority",
    "Suggests a call's priority (1 = most urgent, 9 = least) from what is known when the call "
    "comes in, based on how similar calls were prioritized in 2022 to 2024. It supports review; "
    "the call-taker's decision stands.",
)

tab_one, tab_file = st.tabs(["One call", "A file of calls"])


def why_text(ct, pred):
    """How past calls of this type were prioritized, in words."""
    hist = ref.get("call_type_priority", {}).get(ct["InitialCaseType"])
    if not hist:
        return None
    share = {int(k): v for k, v in hist["share"].items()}
    top_p, top_s = max(share.items(), key=lambda kv: kv[1])
    parts = ", ".join(f"priority {k}: {v:.0%}" for k, v in
                      sorted(share.items(), key=lambda kv: -kv[1]) if v >= 0.01)
    msg = (f"In 2022-2024 there were {hist['n']:,} *{ct['InitialCaseTypeTrans']}* calls "
           f"({parts}).")
    if top_s >= 0.9:
        msg += " The call type alone mostly decides the priority."
    else:
        msg += (" This call type is mixed, so how the call came in, the time and the place "
                "matter more.")
    if pred != top_p:
        msg += f" Here the model suggests {pred} rather than the usual {top_p} because of those details."
    return msg


# ---------------------------------------------------------------- one call
with tab_one:
    call_types = sorted(cats["InitialCaseType"],
                        key=lambda c: (c["InitialCaseTypeTrans"], c["InitialCaseType"]))
    zone_defaults = ref.get("zone_defaults", {})
    form_col, result_col = st.columns([3, 2], gap="large")

    with form_col.container(border=True):
        st.markdown("<div class='card-title'>Call details</div>", unsafe_allow_html=True)
        ct = st.selectbox("Initial call type", call_types,
                          format_func=lambda c: f'{c["InitialCaseTypeTrans"]} ({c["InitialCaseType"]})')
        a, b = st.columns(2)
        received = a.selectbox("How the call came in", cats["CallReceivedType"],
                               index=cats["CallReceivedType"].index("911 System"))
        zone = b.selectbox("Zone", cats["Zone"],
                           index=cats["Zone"].index("14") if "14" in cats["Zone"] else 0)
        now = datetime.now(TEMPE_TIME)
        a, b = st.columns(2)
        day = a.date_input("Date of the call", now.date())
        clock = b.time_input("Time of the call (Tempe)", now.time().replace(second=0, microsecond=0))
        assigned = st.selectbox("Priority the call-taker assigned (optional)", ["Not given"] + classes,
                                help="If given, the app flags it when it is less urgent than "
                                     "the suggestion.")

        d = zone_defaults.get(zone, {})

        def pick(container, label, col, default):
            options = cats[col]
            idx = options.index(default) if default in options else 0
            return container.selectbox(label, options, index=idx)

        with st.expander("Location details (filled in from the zone; change if known)"):
            a, b = st.columns(2)
            beat = pick(a, "Report beat", "ReportBeat", d.get("ReportBeat", "Unknown"))
            district = pick(b, "Report district", "ReportDistrict", d.get("ReportDistrict", "Unknown"))
            area = pick(a, "Character area", "CharacterArea", d.get("CharacterArea", "Unknown"))
            postal = pick(b, "ZIP code", "PostalCode", d.get("PostalCode", "Unknown"))
            place = pick(st, "Place name", "PlaceName", "No place name")

        clicked = st.button("Suggest priority", type="primary", use_container_width=True)

    inputs = {
        "InitialCaseType": ct["InitialCaseType"], "InitialCaseTypeGroup": ct["InitialCaseTypeGroup"],
        "CallReceivedType": received, "Zone": zone, "ReportBeat": beat,
        "ReportDistrict": district, "CharacterArea": area, "PostalCode": postal, "PlaceName": place,
        "OccurrenceWeekday": day.strftime("%A"), "PartOfDay": part_of_day(clock.hour),
        "OccurrenceHour": clock.hour, "OccurrenceMonth": day.month,
    }
    key = tuple(inputs.values())
    if clicked:
        row = prepare(pd.DataFrame([{
            **inputs,
            "OccurrenceDatetime": datetime.combine(day, clock).isoformat(),
            "Priority": None if assigned == "Not given" else assigned,
        }]))
        pred = int(model.predict(row[info["features"]])[0])
        proba = model.predict_proba(row[info["features"]])[0]
        st.session_state["last_call"] = {"key": key, "pred": pred, "proba": proba}
        log_predictions(row, [pred], source="form")

    # Keep the result while the inputs stay the same; hide it once they change.
    last = st.session_state.get("last_call")
    with result_col.container(border=True):
        st.markdown("<div class='card-title'>Suggestion</div>", unsafe_allow_html=True)
        if not last or last["key"] != key:
            st.markdown("<div class='muted'>Fill in the call details and press "
                        "<b>Suggest priority</b>.</div>", unsafe_allow_html=True)
        else:
            pred, proba = last["pred"], last["proba"]
            conf = proba.max()
            conf_txt = f"{conf:.1%}" if conf < 0.995 else "over 99%"
            st.markdown(
                f"<div style='display:flex;gap:1rem;align-items:center;margin:.4rem 0 .8rem 0'>"
                f"<div class='badge' style='background:{PRIORITY_COLORS[pred]}'>{pred}</div>"
                f"<div><div style='font-size:1.1rem;font-weight:650'>Priority {pred}</div>"
                f"<div class='muted'>Model confidence: {conf_txt}</div></div></div>",
                unsafe_allow_html=True)
            if assigned != "Not given":
                if assigned > pred:
                    st.warning(f"Assigned priority {assigned} is **less urgent** than the "
                               f"suggested {pred}. Worth a second look.")
                elif assigned < pred:
                    st.info(f"Assigned priority {assigned} is more urgent than the suggested {pred}.")
                else:
                    st.success("Assigned priority matches the suggestion.")
            probs = pd.DataFrame({"Priority": [str(c) for c in classes], "Chance": proba,
                                  "Suggested": [c == pred for c in classes]})
            st.markdown("<div class='muted'>Chance of each priority for a call like this</div>",
                        unsafe_allow_html=True)
            st.altair_chart(alt.Chart(probs).mark_bar(cornerRadius=2).encode(
                y=alt.Y("Priority:N", sort=None, title=None),
                x=alt.X("Chance:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.condition("datum.Suggested", alt.value(PRIORITY_COLORS[pred]), alt.value("#d5dae2")),
                tooltip=["Priority", alt.Tooltip("Chance:Q", format=".1%")],
            ).properties(height=190), use_container_width=True)
            why = why_text(ct, pred)
            if why:
                st.markdown(f"**Why.** {why}")

# ------------------------------------------------------------- file of calls
with tab_file:
    with st.container(border=True):
        st.markdown(
            "<div class='card-title'>Check a file of calls</div><div class='muted'>Upload a CSV or "
            "Parquet file with the columns listed in <code>models/model_info.json</code>. If it "
            "has a <code>Priority</code> column, the app compares the assigned priority with the "
            "suggestion and lists calls worth a second look.</div>", unsafe_allow_html=True)
        upload = st.file_uploader("Calls file", type=["csv", "parquet"], label_visibility="collapsed")
        if SAMPLE_PATH.exists():
            s1, s2 = st.columns(2)
            if s1.button("Try it with the 1,000-call sample", type="primary", use_container_width=True):
                st.session_state["use_sample"] = True
            s2.download_button("Download the sample file", SAMPLE_PATH.read_bytes(),
                               SAMPLE_PATH.name, mime="text/csv", use_container_width=True)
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
            section(f"Results for {name}", f"Suggested a priority for {len(df):,} calls.")

            known = (df[df["Priority"].notna()] if "Priority" in df.columns
                     else df.iloc[0:0])  # rows with an assigned priority
            if len(known):
                y = known["Priority"].astype(int)
                p = known["PredictedPriority"].astype(int)
                review = known[y > p]
                k1, k2, k3, k4 = st.columns(4)
                kpi(k1, "Matches", f"{(y == p).mean():.1%}",
                    help="Share of calls where the suggestion equals the assigned priority.")
                kpi(k2, "Balanced accuracy", f"{balanced_accuracy_score(y, p):.3f}",
                    help="Average of the share right for each priority, so rare priorities "
                         "count as much as common ones.")
                kpi(k3, "To review", f"{len(review):,}",
                    help="Calls whose assigned priority is less urgent than the suggestion.")
                kpi(k4, "Of those, suggested P1", f"{(review['PredictedPriority'] == 1).sum():,}",
                    help="Calls to review where the suggestion is priority 1 (most urgent).")
                section("Calls to review",
                        "The assigned priority is less urgent than the suggestion. Most urgent "
                        "suggestions first.")
                show = {"OccurrenceDatetime": "When", "InitialCaseType": "Call type",
                        "CallReceivedType": "How received", "Zone": "Zone",
                        "Priority": "Assigned", "PredictedPriority": "Suggested"}
                st.dataframe(review.sort_values("PredictedPriority")[[c for c in show if c in review]]
                             .rename(columns=show), use_container_width=True, hide_index=True)

            with st.expander(f"All {len(df):,} calls"):
                st.dataframe(df, use_container_width=True, hide_index=True)
            b1, b2, _ = st.columns([1, 1, 1])
            b1.download_button("Download results (CSV)", df.to_csv(index=False),
                               "priority_suggestions.csv", use_container_width=True)
            if b2.button("Add to the monitoring log", use_container_width=True):
                log_predictions(df, df["PredictedPriority"].tolist(), source=f"file:{name}")
                st.toast(f"Logged {len(df):,} calls.")
