"""Entry point: a two-page Streamlit app.

Run:  streamlit run app/streamlit_app.py
"""

import streamlit as st

st.set_page_config(page_title="Tempe Call Priority", page_icon="🚓", layout="wide")

pages = st.navigation([
    st.Page("predict.py", title="Predict priority", icon="🔎", url_path="predict", default=True),
    st.Page("monitor.py", title="Monitoring dashboard", icon="📈", url_path="monitor"),
])
pages.run()
