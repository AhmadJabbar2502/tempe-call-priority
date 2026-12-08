"""About page: what the app does, the data, the model and its limits."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import kpi, load_info, page_header, section

info = load_info()
lr, bl = info["test_2025"]["logistic_regression"], info["test_2025"]["baseline"]

page_header(
    "Predicting police call priority in Tempe",
    "When someone calls the Tempe Police, a call-taker gives the call a priority from "
    "<b>1 (most urgent)</b> to <b>9 (least urgent)</b>. This app suggests that priority from "
    "what is known when the call comes in, learned from how past calls were prioritized. "
    "It supports review; the call-taker's decision stands.",
)

k1, k2, k3, k4 = st.columns(4)
kpi(k1, "Calls learned from", f"{info['n_train']:,}", help="July 2022 to December 2024.")
kpi(k2, "Accuracy on 2025", f"{lr['accuracy']:.1%}", f"{lr['accuracy'] - bl['accuracy']:+.1%} vs baseline",
    help="Tested once on all 134,461 calls of 2025, which the model never saw in training.")
kpi(k3, "Priority-1 calls missed", f"{lr['p1_missed']}", f"{lr['p1_missed'] - bl['p1_missed']:+d} vs baseline",
    delta_color="inverse", help="Most urgent calls that got a different suggestion in 2025.")
kpi(k4, "Model file", "40 KB", help="Logistic regression with its encoding, saved as one .pkl file.")

# ------------------------------------------------------------ how to use
section("What each page does")
c1, c2, c3 = st.columns(3)
pages = [
    (c1, "About", "This page: the data, the model and its limits."),
    (c2, "Monitoring dashboard",
     "Checks whether new calls still look like the training data and whether the model "
     "is still accurate, month by month."),
    (c3, "Predict priority",
     "Get a suggested priority for one call, with the reason, or check a whole file of calls."),
]
for col, title, text in pages:
    with col.container(border=True, height=140):
        st.markdown(f"<div class='card-title'>{title}</div><div class='muted'>{text}</div>",
                    unsafe_allow_html=True)

# ------------------------------------------------------------ data
section("Data")
st.markdown(
    "Tempe Police **Calls for Service** from the City of Tempe's open data portal "
    "([data.tempe.gov](https://data.tempe.gov/)), pulled through its public API. The model uses "
    "only what is known at the start of a call:\n"
    "- **Call type** and its group\n"
    "- **How the call came in** (911, non-emergency line, officer-initiated, ...)\n"
    "- **Location**: zone, beat, district, area, ZIP code, named place\n"
    "- **Time**: hour, weekday, month\n\n"
    "Fields filled in after police respond, such as the final call type or how the call was "
    "cleared, are left out: the model could not know them in real use."
)

# ------------------------------------------------------------ model
section("Model")
st.markdown(
    f"**Logistic regression**, trained on {info['n_train']:,} calls from July 2022 to 2024 and "
    "tested once on all of 2025. Of the models tried (including random forest and XGBoost), it "
    "had the highest accuracy on 2024, and it is small and simple. It is compared with a "
    "**baseline** that always gives the most common priority for the call type."
)
table = pd.DataFrame({
    "2025 results": ["Accuracy", "Balanced accuracy", "Priority-1 calls missed",
                     "Suggested less urgent than assigned"],
    "Model": [f"{lr['accuracy']:.1%}", f"{lr['balanced_accuracy']:.3f}",
              f"{lr['p1_missed']:,}", f"{lr['downgrades']:,}"],
    "Baseline": [f"{bl['accuracy']:.1%}", f"{bl['balanced_accuracy']:.3f}",
                 f"{bl['p1_missed']:,}", f"{bl['downgrades']:,}"],
})
st.dataframe(table, hide_index=True, use_container_width=False, width=560)
st.caption("Balanced accuracy averages the share right for each priority, so rare priorities "
           "count as much as common ones.")

# ------------------------------------------------------------ limits
section("Limits")
st.markdown(
    "- **The call type decides most of it.** About 93% of calls get the usual priority for their "
    "call type. The hard cases are mixed call types (for example Trespassing or Agency Assist), "
    "and the model gets those wrong more often.\n"
    "- **Priority 6 is almost never suggested.** It is about 0.2% of calls and looks like other "
    "priorities from the information available.\n"
    "- **It learns past practice.** If prioritization rules change, the model needs retraining; "
    "the monitoring dashboard is there to catch that.\n"
    "- **Call details are not used.** The model does not read the caller's description, which "
    "call-takers rely on."
)

st.caption("MLOps class project by Ahmad Jabbar and Vidushi Bhar · "
           "[Code on GitHub](https://github.com/AhmadJabbar2502/tempe-call-priority)")
