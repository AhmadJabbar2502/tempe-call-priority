"""Entry point: a three-page Streamlit app (about, monitoring dashboard, predict).

Run:  streamlit run app/streamlit_app.py   (from the repo root, so .streamlit/config.toml applies)
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import apply_style

st.set_page_config(page_title="Tempe Call Priority", page_icon="🚓", layout="wide",
                   initial_sidebar_state="expanded")
apply_style()

page = st.navigation([
    st.Page("about.py", title="About", default=True),  # served at /
    st.Page("monitor.py", title="Monitoring dashboard", url_path="monitor"),
    st.Page("predict.py", title="Predict priority", url_path="predict"),
])

with st.sidebar:
    st.markdown("<div class='side-brand'>Tempe Call Priority</div>"
                "<div class='side-note'>Suggests a police call's priority from what is known "
                "when the call comes in.</div>", unsafe_allow_html=True)

page.run()
