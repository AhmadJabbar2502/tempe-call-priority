"""About page: what the app does, the data, the model and its limits."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_info

info = load_info()
lr, bl = info["test_2025"]["logistic_regression"], info["test_2025"]["baseline"]

st.title("About this app")
st.write(
    "When someone calls the Tempe Police, a call-taker gives the call a priority, from "
    "**1 (most urgent)** to **9 (least urgent)**. This app suggests a priority using only "
    "what is known when the call comes in, based on how about 386,000 similar calls were "
    "prioritized from July 2022 to 2024. It is meant to support review: the call-taker's "
    "decision stands."
)

st.subheader("How to use it")
st.markdown(
    "- **Predict priority → One call:** pick the call type, how it came in, the zone, date "
    "and time, then press *Suggest priority*. If you also enter the priority the call-taker "
    "gave, the app flags it when that is **less urgent** than the suggestion.\n"
    "- **Predict priority → A file of calls:** upload a CSV or Parquet file, or try the "
    "built-in sample of 1,000 calls from 2024. You get a suggestion for every call and a list "
    "of calls worth a second look.\n"
    "- **Monitoring dashboard:** checks whether new calls still look like the training data "
    "(data drift) and whether the model is still accurate, month by month."
)

st.subheader("Data")
st.markdown(
    "Tempe Police Calls for Service, from the City of Tempe's open data portal "
    "([data.tempe.gov](https://data.tempe.gov/)), pulled through its public API. "
    "The model uses only fields known at the start of a call: call type, how the call came "
    "in, location (zone, beat, district, area, ZIP, named place) and time (hour, weekday, "
    "month). Anything filled in after police respond, such as the final call type or how "
    "the call was cleared, is left out, because the model could not know it in real use."
)

st.subheader("Model")
st.write(
    f"Logistic regression, trained on {info['n_train']:,} calls from {info['trained_on']}, "
    "then tested once on all of 2025, which it never saw in training. Of the models tried "
    "(including random forest and XGBoost), it had the highest accuracy on 2024, and it is "
    "small and simple."
)
table = pd.DataFrame({
    "": ["Accuracy", "Balanced accuracy", "Priority-1 calls missed", "Calls suggested less urgent than assigned"],
    "This model": [f"{lr['accuracy']:.1%}", f"{lr['balanced_accuracy']:.3f}",
                   f"{lr['p1_missed']:,}", f"{lr['downgrades']:,}"],
    "Baseline (most common priority per call type)": [
        f"{bl['accuracy']:.1%}", f"{bl['balanced_accuracy']:.3f}",
        f"{bl['p1_missed']:,}", f"{bl['downgrades']:,}"],
})
st.dataframe(table, hide_index=True, use_container_width=True)
st.caption("Scores on the 134,461 calls of 2025. Balanced accuracy is the average of "
           "the share right for each priority, so rare priorities count as much as common ones.")

st.subheader("Limits")
st.markdown(
    "- **The call type decides most of it.** About 93% of calls get the usual priority "
    "for their call type. The hard cases are mixed call types (for example Trespassing or "
    "Agency Assist), and the model gets those wrong more often.\n"
    "- **Priority 6 is almost never suggested.** It is about 0.2% of calls and looks like "
    "other priorities from the information available.\n"
    "- **It learns past practice.** If prioritization rules change, the model needs "
    "retraining; the monitoring dashboard is there to catch that.\n"
    "- **Call details are not used.** The model does not read the caller's description, "
    "which call-takers rely on."
)

st.caption("MLOps class project by Ahmad Jabbar and Vidushi Bhar. "
           "Code: [github.com/AhmadJabbar2502/tempe-call-priority]"
           "(https://github.com/AhmadJabbar2502/tempe-call-priority)")
