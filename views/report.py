import html

import matplotlib.pyplot as plt
import streamlit as st

from src.auth import get_assessment, list_assessments, save_assessment
from src.backend_trace import waterfall_figure
from src.report_pdf import build_pdf
from src.risk_engine import HIGH_BAND, NOTES, TONES, next_steps, recommendations, verdict_of

user = st.session_state.get("user")
payload = st.session_state.get("last_result")
if payload is None and user:
    rows = list_assessments(user)
    if rows:
        payload = get_assessment(user, rows[0]["id"])
if payload is None:
    st.title("My risk report")
    st.info("No assessment to show yet.")
    st.page_link("views/assessment.py", label="Start a health assessment", icon=":material/assignment:")
    st.stop()


def pct(p):
    return f"{p * 100:.1f}%"


point, low, high = payload["point"], payload["low"], payload["high"]
is_range = abs(high - low) > 1e-9
headline_num = f"{pct(low)} to {pct(high)}" if is_range else pct(point)
v = verdict_of(payload["category"])
accent, text_c, bg = TONES[v["tone"]]

# gauge: green below the screening threshold, amber up to HIGH_BAND, red above
SCALE = 0.6
thr = payload["threshold"]
w1 = thr / SCALE * 100
w2 = (HIGH_BAND - thr) / SCALE * 100
w3 = 100 - w1 - w2
pos = min(point, SCALE) / SCALE * 100

st.title("My risk report")
st.caption(f"Assessment date: {payload['ts']}")
st.markdown(
    f"<div class='gi-verdict' style='--c:{accent};--t:{text_c};--bg:{bg}'>"
    f"<div class='gi-vtop'><span class='gi-vicon'>{v['icon']}</span>"
    f"<span class='gi-vhead'>{v['headline']}</span></div>"
    f"<p class='gi-vmsg'>{v['message']}</p>"
    f"<div class='gi-est'><span class='n'>{headline_num}</span>"
    f"<span class='t'>estimated screening probability</span></div>"
    f"<div class='gi-gauge'>"
    f"<div class='seg' style='width:{w1:.1f}%;background:#2A9D8F'></div>"
    f"<div class='seg' style='width:{w2:.1f}%;background:#E8A23A'></div>"
    f"<div class='seg' style='width:{w3:.1f}%;background:#D9480F'></div>"
    f"<div class='gi-pin' style='left:{pos:.1f}%'><span>{pct(point)}</span></div></div>"
    f"<div class='gi-scale'><span>Low risk signal</span><span>Possible risk</span>"
    f"<span>Higher risk</span></div></div>",
    unsafe_allow_html=True,
)
for f in payload["flags"]:
    st.warning(f)

tab_sum, tab_why, tab_rec, tab_next, tab_save = st.tabs(
    ["Summary", "Why this estimate", "Recommendations", "What should I do next?", "Save and download"]
)

with tab_sum:
    st.write(
        f"Your estimate is higher than **{payload['percentile']:.0f}%** of the "
        f"{payload['n_test']:,} respondents in the model's held-out test data."
    )
    band = payload.get("band")
    if band and band.get("observed") is not None:
        st.write(
            f"Among test respondents whose estimates fell in the same band, "
            f"**{band['observed'] * 100:.0f}%** reported diabetes or prediabetes. "
            f"That band holds {band['share'] * 100:.0f}% of the test respondents."
        )
    st.write(
        "The estimate is a screening probability learned from a US health survey. The colours group "
        "estimates around the screening threshold used in this project. They are not clinical risk classes. "
        "A low result does not mean there is no risk."
    )
    st.info("This tool is not a diagnosis. Only a clinical evaluation can diagnose diabetes.")

with tab_why:
    st.subheader("Top three factors")
    for f in payload["factors"]:
        up = f["direction"] == "higher"
        chip = ("<span class='gi-chip gi-up'>&#9650; Raised the estimate</span>" if up
                else "<span class='gi-chip gi-down'>&#9660; Lowered the estimate</span>")
        st.markdown(chip, unsafe_allow_html=True)
        st.markdown(f"**{f['label']}: {f['answer']}**")
        note = NOTES.get(f["feature"])
        if note:
            st.caption(note)
    st.caption(
        "These are associations the model learned from survey data. They do not show what "
        "causes diabetes."
    )
    if payload["unsure"]:
        st.caption("The explanation treats Not sure answers as No.")
    with st.expander("Technical detail: SHAP waterfall"):
        try:
            fig = waterfall_figure(payload)
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Contributions are on the raw model scale before calibration, so the total differs from the percentage shown.")
        except Exception:
            st.caption("The technical chart could not be drawn for this assessment.")

with tab_rec:
    st.caption("General educational information. It does not mean that changing any factor will lower your risk.")
    palette = ["#2878B8", "#2A9D8F", "#E8A23A", "#173B67"]
    for i, (topic, text) in enumerate(recommendations(payload["answers"])):
        st.markdown(
            f"<div class='gi-rec' style='--c:{palette[i % len(palette)]}'>"
            f"<b>{html.escape(topic)}</b><br>{html.escape(text)}</div>",
            unsafe_allow_html=True,
        )

with tab_next:
    st.subheader("What should I do next?")
    for step in next_steps(payload["category"]):
        st.markdown(f"- {step}")

with tab_save:
    st.download_button(
        "Download PDF report", data=build_pdf(payload),
        file_name="screening_report.pdf", mime="application/pdf",
        icon=":material/download:", type="primary",
    )
    if user:
        if st.button("Save this assessment to my history", icon=":material/save:"):
            save_assessment(user, payload)
            st.success("Saved. Open Assessment History to view it.")
    else:
        st.info("Sign in from the sidebar to save assessments to your history.")
    st.caption(
        "Saving stores your answers and the result under your account. Please do not enter real "
        "health data in this prototype."
    )
