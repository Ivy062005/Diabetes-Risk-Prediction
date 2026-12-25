import streamlit as st

from src.app_utils import FEATURE_SPECS
from src.backend_trace import trace_result
from src.risk_engine import STEPS, UNSURE, UNSURE_ALLOWED, get_engine

YESNO = {1: "Yes", 0: "No", UNSURE: "Not sure"}

TIPS = [
    ("Why we ask about conditions",
     "High blood pressure and high cholesterol are common health conditions that often appear together "
     "with diabetes in survey data. If you are unsure about an answer, choose the closest one or check "
     "with your doctor. The estimate is only as accurate as the answers."),
    ("Why we ask about general health",
     "Your own rating of your general health is the strongest signal this model uses. "
     "It partly reflects health problems a person already has."),
    ("About habits and access",
     "Habits such as diet and activity are useful general health information. In this model they have "
     "smaller effects once your other answers are known."),
    ("About personal details",
     "Age, BMI and background details help the model compare you with similar survey respondents. "
     "They describe population patterns and not a personal forecast."),
]


def reset():
    st.session_state.answers = {}
    st.session_state.step = 0
    st.session_state.ver = st.session_state.get("ver", 0) + 1
    st.session_state.bmi_ver = 0
    st.session_state.pop("last_result", None)


def stepper(step):
    items = []
    for i, (title, _, _) in enumerate(STEPS):
        cls = "done" if i < step else ("now" if i == step else "")
        mark = "&#10003; " if i < step else f"{i + 1}. "
        items.append(f"<div class='gi-step {cls}'>{mark}{title}</div>")
    return "<div class='gi-stepper'>" + "".join(items) + "</div>"


def ask(name):
    """One question. Answers live in st.session_state.answers (None until answered)."""
    spec = FEATURE_SPECS[name]
    label = spec["label"]
    cur = st.session_state.answers.get(name)
    suffix = f"_{st.session_state.bmi_ver}" if name == "BMI" else ""
    key = f"q_{name}_{st.session_state.ver}{suffix}"
    kind = spec["kind"]

    if kind == "yesno":
        opts = [1, 0] + ([UNSURE] if name in UNSURE_ALLOWED else [])
        val = st.segmented_control(label, opts, format_func=YESNO.get, default=cur,
                                   key=key, help=spec.get("help"))
    elif kind == "choice":
        opts = list(spec["options"])
        if len(opts) <= 5:
            val = st.segmented_control(label, opts, format_func=lambda v: spec["options"][v],
                                       default=cur, key=key)
        else:
            val = st.selectbox(label, opts, index=opts.index(cur) if cur in opts else None,
                               format_func=lambda v: spec["options"][v],
                               placeholder="Select an option", key=key)
    else:
        val = st.number_input(label, min_value=spec["min"], max_value=spec["max"],
                              value=cur, step=1, placeholder="Enter a number", key=key)
    st.session_state.answers[name] = val


if "answers" not in st.session_state:
    reset()

step = st.session_state.step
title, subtitle, feats = STEPS[step]

st.markdown(stepper(step), unsafe_allow_html=True)
left, right = st.columns([3, 1.25])

with left:
    st.caption(f"STEP {step + 1} OF {len(STEPS)}  |  {title.upper()}")
    st.header(subtitle)
    with st.container(border=True):
        for name in feats:
            ask(name)
        if step == len(STEPS) - 1:
            with st.expander("Work out my BMI from height and weight"):
                h = st.number_input("Height (cm)", 100, 230, 170, key="bmi_h")
                w = st.number_input("Weight (kg)", 30, 250, 70, key="bmi_w")
                if st.button("Use this BMI"):
                    bmi = int(min(max(round(w / ((h / 100) ** 2)), 12), 98))
                    st.session_state.answers["BMI"] = bmi
                    st.session_state.bmi_ver += 1
                    st.rerun()

    complete = all(st.session_state.answers.get(n) is not None for n in feats)
    b1, b2, _ = st.columns([1, 2, 4])
    if step > 0 and b1.button("Back"):
        st.session_state.step -= 1
        st.rerun()
    last_step = step == len(STEPS) - 1
    if b2.button("See my results" if last_step else "Continue", type="primary", disabled=not complete):
        if last_step:
            result = get_engine().assess(st.session_state.answers)
            trace_result(result)  # prints the result and the waterfall in the VS Code terminal
            st.session_state.last_result = result
            st.switch_page("views/report.py")
        else:
            st.session_state.step += 1
            st.rerun()
    if not complete:
        st.caption("Please answer every question on this page to continue.")

with right:
    tip_title, tip_text = TIPS[step]
    st.markdown(f"<div class='gi-tip'><b>{tip_title}</b><br><br>{tip_text}</div>", unsafe_allow_html=True)
    st.caption("Your answers are used for screening estimation only.")
