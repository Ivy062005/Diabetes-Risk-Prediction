import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.auth import sidebar_account  # noqa: E402
from src.risk_engine import APP_NAME  # noqa: E402
from src.style import apply_style  # noqa: E402

st.set_page_config(page_title=APP_NAME, page_icon=":material/monitor_heart:", layout="wide")
apply_style()

patient = [
    st.Page("views/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("views/assessment.py", title="Health Assessment", icon=":material/assignment:"),
    st.Page("views/report.py", title="My Risk Report", icon=":material/summarize:"),
    st.Page("views/history.py", title="Assessment History", icon=":material/history:"),
    st.Page("views/learn.py", title="Learn", icon=":material/menu_book:"),
    st.Page("views/profile.py", title="My Profile", icon=":material/person:"),
    st.Page("views/about.py", title="About this Estimator", icon=":material/info:"),
]
research = [
    st.Page("views/performance.py", title="Model Performance", icon=":material/analytics:"),
    st.Page("views/calibration.py", title="Model Calibration", icon=":material/tune:"),
    st.Page("views/thresholds.py", title="Threshold Explorer", icon=":material/linear_scale:"),
    st.Page("views/fairness.py", title="Fairness and Bias", icon=":material/balance:"),
    st.Page("views/methodology.py", title="Dataset and Methodology", icon=":material/science:"),
]

nav = st.navigation({"Patient portal": patient, "Research portal": research})
sidebar_account()
nav.run()
