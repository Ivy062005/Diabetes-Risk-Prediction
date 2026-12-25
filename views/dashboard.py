import pandas as pd
import streamlit as st

from src.auth import get_assessment, list_assessments
from src.risk_engine import APP_NAME, TONES, show_answer, verdict_of

st.markdown(
    f"<div class='gi-hero'><h1>{APP_NAME}</h1>"
    "<p>Explainable diabetes risk screening. Answer a few questions, understand your estimate "
    "and see which factors shaped it.</p></div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='gi-tiles'>"
    "<div class='gi-tile' style='--c:#2878B8'><b>Guided assessment</b>"
    "<p>Four short steps. Every question is plain language.</p></div>"
    "<div class='gi-tile' style='--c:#2A9D8F'><b>Explainable results</b>"
    "<p>See the main factors behind your estimate in words and charts.</p></div>"
    "<div class='gi-tile' style='--c:#E8A23A'><b>Private and optional</b>"
    "<p>No account needed. Save and delete your results whenever you like.</p></div>"
    "</div>",
    unsafe_allow_html=True,
)

if st.button("Start your health assessment", type="primary", icon=":material/arrow_forward:"):
    st.switch_page("views/assessment.py")

user = st.session_state.get("user")
rows = list_assessments(user) if user else []

c1, c2 = st.columns([3, 2])
with c1:
    if not user:
        st.markdown(
            "<div class='gi-card'><div class='gi-label'>Welcome</div>"
            "<p>You can start without an account. Sign in from the sidebar if you want to "
            "save results and compare them over time.</p></div>",
            unsafe_allow_html=True,
        )
    elif not rows:
        st.markdown(
            "<div class='gi-card'><div class='gi-label'>No assessments yet</div>"
            "<p>Complete your first assessment and save it. It will appear here.</p></div>",
            unsafe_allow_html=True,
        )
    else:
        last = rows[0]
        payload = get_assessment(user, last["id"])
        v = verdict_of(last["category"])
        accent, text_c, bg = TONES[v["tone"]]
        headline = (f"{last['point'] * 100:.1f}%" if abs(last["high"] - last["low"]) < 1e-9
                    else f"{last['low'] * 100:.1f}% to {last['high'] * 100:.1f}%")
        st.markdown(
            f"<div class='gi-verdict' style='--c:{accent};--t:{text_c};--bg:{bg}'>"
            f"<div class='gi-label'>Latest assessment, {last['ts']}</div>"
            f"<div class='gi-vtop'><span class='gi-vicon'>{v['icon']}</span>"
            f"<span class='gi-vhead'>{v['headline']}</span></div>"
            f"<div class='gi-est'><span class='n'>{headline}</span>"
            f"<span class='t'>estimated screening probability</span></div></div>",
            unsafe_allow_html=True,
        )
        if payload:
            a = payload["answers"]
            m1, m2, m3 = st.columns(3)
            m1.metric("BMI", show_answer("BMI", a.get("BMI")), border=True)
            m2.metric("Age group", show_answer("Age", a.get("Age")), border=True)
            m3.metric("General health", show_answer("GenHlth", a.get("GenHlth")), border=True)
        if len(rows) >= 2:
            df = pd.DataFrame(rows[::-1])
            df["Estimate (%)"] = df["point"] * 100
            st.subheader("Trend")
            st.line_chart(df.set_index("ts")["Estimate (%)"], color="#2878B8")
            st.caption("Changes in the screening estimate are not changes in diabetes status.")
with c2:
    st.page_link("views/history.py", label="View assessment history", icon=":material/history:")
    st.page_link("views/learn.py", label="Learn about diabetes screening", icon=":material/menu_book:")
    st.page_link("views/about.py", label="About this estimator", icon=":material/info:")
    st.info("This tool is not a diagnosis. Only a clinical evaluation can diagnose diabetes.")
