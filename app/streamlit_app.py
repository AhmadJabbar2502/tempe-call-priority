"""Entry point: a three-page Streamlit app (predict, monitor, about).

Run:  streamlit run app/streamlit_app.py
"""

import streamlit as st

st.set_page_config(page_title="Tempe Call Priority", page_icon="🚓", layout="wide")

pages = st.navigation([
    st.Page("predict.py", title="Predict priority", icon="🔎", url_path="predict", default=True),
    st.Page("monitor.py", title="Monitoring dashboard", icon="📈", url_path="monitor"),
    st.Page("about.py", title="About", icon="ℹ️", url_path="about"),
])
pages.run()
