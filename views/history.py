import pandas as pd
import streamlit as st

from src.auth import clear_assessments, delete_assessment, get_assessment, list_assessments
from src.report_pdf import build_pdf
from src.risk_engine import label_of, show_answer

st.title("Assessment history")
user = st.session_state.get("user")
if not user:
    st.info("Sign in from the sidebar to see your saved assessments.")
    st.stop()

st.caption(
    "Only you can see assessments saved under your account. You can delete any of them at any time. "
    "Please do not enter real health data in this prototype."
)
rows = list_assessments(user)
if not rows:
    st.write("Nothing saved yet. Complete an assessment and choose Save on the report page.")
    st.page_link("views/assessment.py", label="Start a health assessment", icon=":material/assignment:")
    st.stop()


def headline(r):
    if abs(r["high"] - r["low"]) < 1e-9:
        return f"{r['point'] * 100:.1f}%"
    return f"{r['low'] * 100:.1f}% to {r['high'] * 100:.1f}%"


df = pd.DataFrame(rows)
df["Estimate (%)"] = df["point"] * 100
st.subheader("Timeline")
st.line_chart(df.iloc[::-1].set_index("ts")["Estimate (%)"])
st.caption("A change in the screening estimate is not a change in actual diabetes status.")

table = pd.DataFrame({
    "Saved at": [r["ts"] for r in rows],
    "Estimate": [headline(r) for r in rows],
    "Category": [r["category"] for r in rows],
})
st.dataframe(table, hide_index=True)

labels = {r["id"]: f"{r['ts']}  |  {headline(r)}" for r in rows}
ids = [r["id"] for r in rows]

st.subheader("Open, download or delete one assessment")
chosen = st.selectbox("Assessment", ids, format_func=labels.get)
payload = get_assessment(user, chosen)
c1, c2, c3 = st.columns(3)
if c1.button("Open report", icon=":material/summarize:"):
    st.session_state.last_result = payload
    st.switch_page("views/report.py")
c2.download_button("Download PDF", data=build_pdf(payload),
                   file_name=f"screening_report_{chosen}.pdf", mime="application/pdf",
                   icon=":material/download:")
confirm = c3.checkbox("Confirm delete")
if c3.button("Delete this assessment", disabled=not confirm):
    delete_assessment(user, chosen)
    st.rerun()

st.subheader("Compare two assessments")
if len(ids) < 2:
    st.caption("Save at least two assessments to compare them.")
else:
    a_id = st.selectbox("Earlier", ids, index=len(ids) - 1, format_func=labels.get, key="cmp_a")
    b_id = st.selectbox("Later", ids, index=0, format_func=labels.get, key="cmp_b")
    pa, pb = get_assessment(user, a_id), get_assessment(user, b_id)
    if a_id == b_id:
        st.caption("Choose two different assessments.")
    else:
        d = (pb["point"] - pa["point"]) * 100
        st.metric("Change in estimate (percentage points)", f"{d:+.1f}", border=True)
        changes = [
            {"Indicator": label_of(k), "Earlier": show_answer(k, pa["answers"][k]),
             "Later": show_answer(k, pb["answers"][k])}
            for k in pa["answers"] if pa["answers"][k] != pb["answers"].get(k)
        ]
        if changes:
            st.dataframe(pd.DataFrame(changes), hide_index=True)
        else:
            st.write("The reported answers are identical.")
        st.caption("Changes in the estimate are not changes in diabetes status.")

st.divider()
confirm_all = st.checkbox("I want to delete my whole assessment history")
if st.button("Delete all my assessments", disabled=not confirm_all):
    clear_assessments(user)
    st.rerun()
