import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.app_utils import FEATURE_SPECS  # noqa: E402
from src.auth import save_result, sidebar_account  # noqa: E402
from src.calibration import CalibratedModel  # noqa: E402,F401

st.set_page_config(page_title="Diabetes risk estimator", layout="wide")

st.markdown(
    """
<style>
.block-container {max-width: 1050px; padding-top: 2rem; padding-bottom: 10rem;}
div[data-testid="stSegmentedControl"] button {font-weight: 600;}
.stApp {background: linear-gradient(180deg, #e8f0fe 0%, #ffffff 360px);}
h1, h2, h3 {color: #1e3a8a;}
.st-key-resultbar {
   position: fixed !important; bottom: 0; left: 0; right: 0; width: 100vw;
    z-index: 100; padding: 0.8rem 2.5rem; box-shadow: 0 -4px 18px rgba(0,0,0,0.18);
}
/* sidebar always sits above the footer, so the footer never covers its buttons */
section[data-testid="stSidebar"] {z-index: 1000000 !important;}
/* when the sidebar is open, push the footer content to the right of it */
.stApp:has(section[data-testid="stSidebar"][aria-expanded="true"]) .st-key-resultbar {
    padding-left: 26rem;
}
.st-key-resultbar * {color: #ffffff !important;}
.res-label {font-size: 0.85rem; opacity: 0.9;}
.res-value {font-size: 2.2rem; font-weight: 700; line-height: 1.1;}
.track {position: relative; height: 14px; margin-top: 0.7rem;
        background: rgba(255,255,255,0.28); border-radius: 7px;}
.fill {height: 100%; background: #ffffff; border-radius: 7px;}
.mark {position: absolute; top: -4px; width: 3px; height: 22px; background: #facc15;}
.avg {position: absolute; top: -2px; width: 2px; height: 18px; background: #cbd5e1;}
.legend {font-size: 0.72rem; opacity: 0.85; margin-top: 0.35rem;}
</style>
""",
    unsafe_allow_html=True,
)

GROUPS = {
    "Health conditions": ["HighBP", "HighChol", "CholCheck", "Stroke",
                          "HeartDiseaseorAttack", "DiffWalk"],
    "Lifestyle": ["BMI", "Smoker", "PhysActivity", "Fruits", "Veggies",
                  "HvyAlcoholConsump"],
    "Health status and access": ["GenHlth", "MentHlth", "PhysHlth",
                                 "AnyHealthcare", "NoDocbcCost"],
    "Background": ["Sex", "Age", "Education", "Income"],
}

MODIFIABLE = {
    "BMI": ("Lower BMI to 24", lambda v: min(v, 24)),
    "PhysActivity": ("Be physically active", lambda v: 1),
    "Smoker": ("Not smoke", lambda v: 0),
    "Fruits": ("Eat fruit daily", lambda v: 1),
    "Veggies": ("Eat vegetables daily", lambda v: 1),
    "HvyAlcoholConsump": ("Avoid heavy drinking", lambda v: 0),
}


@st.cache_resource
def load_assets():
    model = joblib.load(ROOT / "models" / "final_calibrated.joblib")
    cols = joblib.load(ROOT / "models" / "feature_names.joblib")
    with open(ROOT / "models" / "thresholds.json") as f:
        thr = json.load(f)
    with open(ROOT / "models" / "feature_stats.json") as f:
        stats = json.load(f)
    explainer = shap.TreeExplainer(model.base)
    return model, cols, thr, stats, explainer


model, cols, thr, stats, explainer = load_assets()
threshold = thr["recall70"]
prevalence = stats["_meta"]["prevalence"]


def init_state():
    """Give every input a starting value (the typical person in the data)."""
    for name in cols:
        key = f"in_{name}"
        if key in st.session_state:
            continue
        spec = FEATURE_SPECS.get(name)
        v = int(round(stats[name]["median"]))
        if spec and spec["kind"] == "number":
            v = int(min(max(v, spec["min"]), spec["max"]))
        elif spec and spec["kind"] == "choice" and v not in spec["options"]:
            v = list(spec["options"])[0]
        st.session_state[key] = v


def apply_bmi():
    h = st.session_state["bmi_h"] / 100
    w = st.session_state["bmi_w"]
    st.session_state["in_BMI"] = int(min(max(round(w / (h * h)), 12), 98))


def widget(name, spec, label):
    key = f"in_{name}"
    if spec is None:
        return st.number_input(label, key=key, label_visibility="collapsed")
    if spec["kind"] == "yesno":
        return st.segmented_control(
            label, [0, 1], format_func=lambda v: "Yes" if v else "No",
            key=key, label_visibility="collapsed",
        )
    if spec["kind"] == "choice":
        opts = spec["options"]
        if len(opts) <= 5:
            return st.segmented_control(
                label, list(opts), format_func=lambda v: opts[v],
                key=key, label_visibility="collapsed",
            )
        return st.selectbox(
            label, list(opts), format_func=lambda v: opts[v],
            key=key, label_visibility="collapsed",
        )
    return st.number_input(
        label, min_value=spec["min"], max_value=spec["max"], step=1,
        key=key, label_visibility="collapsed",
    )


def read_input(name):
    spec = FEATURE_SPECS.get(name)
    label = spec["label"] if spec else name
    left, right = st.columns([2, 3], vertical_alignment="center")
    left.markdown(f"**{label}**")
    with right:
        v = widget(name, spec, label)
    if v is None:  # a segmented control was cleared
        v = int(round(stats[name]["median"]))
    return v


def describe(name, value):
    spec = FEATURE_SPECS.get(name)
    if spec is None:
        return f"{name} = {value}"
    if spec["kind"] == "yesno":
        return f"{spec['label']}: {'Yes' if value == 1 else 'No'}"
    if spec["kind"] == "choice":
        return f"{spec['label']}: {spec['options'].get(value, value)}"
    return f"{spec['label']}: {value}"


init_state()
sidebar_account()

with st.sidebar.expander("BMI helper"):
    st.number_input("Height (cm)", 100, 230, 170, key="bmi_h")
    st.number_input("Weight (kg)", 30, 250, 70, key="bmi_w")
    st.button("Use this BMI", on_click=apply_bmi)

st.title("Diabetes Risk Estimator")
st.caption("Research prototype trained on the CDC BRFSS 2015 survey")
st.warning(
    "This diabetes risk estimator shows how likely a person with a given "
    "health and lifestyle profile is to have diabetes or prediabetes. "
    "Answer the questions below about health conditions, lifestyle, general "
    "health and background, and the estimate updates as soon as you change "
    "an answer. You will also see which answers pushed the estimate up or "
    "down, and what would change if one adjustable habit were different."
)

values, placed = {}, set()
for title, names in GROUPS.items():
    names = [n for n in names if n in cols]
    if not names:
        continue
    with st.container(border=True):
        st.subheader(title)
        for name in names:
            values[name] = read_input(name)
            placed.add(name)

leftovers = [n for n in cols if n not in placed]
if leftovers:
    with st.container(border=True):
        st.subheader("Other")
        for name in leftovers:
            values[name] = read_input(name)

# ---------- prediction ----------
row = pd.DataFrame([values], columns=cols)
p = float(model.predict_proba(row)[0, 1])
above = p >= threshold

colour = "#c2410c" if above else "#1d4ed8"
st.markdown(
    f"<style>.st-key-resultbar {{background: {colour};}}</style>",
    unsafe_allow_html=True,
)
scale = max(0.5, p * 1.15, threshold * 1.5)
verdict = (
    f"Above the screening threshold ({threshold:.1%})"
    if above else f"Below the screening threshold ({threshold:.1%})"
)

with st.container(key="resultbar"):
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    c1.markdown(
        f"<div class='res-label'>Estimated risk</div>"
        f"<div class='res-value'>{p:.1%}</div>",
        unsafe_allow_html=True,
    )
    c2.markdown(
        f"<div class='res-label'><b>{verdict}</b> | training average "
        f"{prevalence:.1%}</div>"
        f"<div class='track'><div class='fill' style='width:{p / scale * 100:.1f}%'></div>"
        f"<div class='mark' style='left:{threshold / scale * 100:.1f}%'></div>"
        f"<div class='avg' style='left:{prevalence / scale * 100:.1f}%'></div></div>"
        f"<div class='legend'>Yellow line: screening threshold. Grey line: "
        f"training average.</div>",
        unsafe_allow_html=True,
    )

# ---------- details ----------
sv_row = np.asarray(explainer.shap_values(row))[0]
tab_why, tab_what, tab_save, tab_about = st.tabs(
    ["Why this estimate", "What if", "Save and download", "How to read this"]
)

with tab_why:
    left, right = st.columns([3, 2])
    with left:
        exp = shap.Explanation(
            values=sv_row,
            base_values=float(np.ravel(explainer.expected_value)[0]),
            data=row.iloc[0].values,
            feature_names=list(cols),
        )
        shap.plots.waterfall(exp, max_display=10, show=False)
        fig = plt.gcf()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Bars show contributions on the model's raw log-odds scale, before "
            "calibration, so the total differs from the percentage shown. Red "
            "pushes the estimate up and blue pushes it down. They describe what "
            "the model used, not what causes diabetes."
        )
    with right:
        order = np.argsort(sv_row)
        raising = [cols[i] for i in order[::-1] if sv_row[i] > 0.02][:3]
        lowering = [cols[i] for i in order if sv_row[i] < -0.02][:3]
        st.subheader("In plain words")
        if raising:
            st.markdown("**Main factors raising the estimate**")
            for n in raising:
                st.write("- " + describe(n, values[n]))
        if lowering:
            st.markdown("**Main factors lowering the estimate**")
            for n in lowering:
                st.write("- " + describe(n, values[n]))
        if not raising and not lowering:
            st.write("No single factor moves this estimate much.")

with tab_what:
    changes = []
    for feat, (label, change) in MODIFIABLE.items():
        if feat not in cols:
            continue
        new_val = change(values[feat])
        if new_val == values[feat]:
            continue
        alt = row.copy()
        alt[feat] = new_val
        p_alt = float(model.predict_proba(alt)[0, 1])
        changes.append({
            "If the person were to": label,
            "New estimate": f"{p_alt:.1%}",
            "Change (points)": round((p_alt - p) * 100, 2),
        })
    if changes:
        st.dataframe(pd.DataFrame(changes), hide_index=True)
        st.caption(
            "These are changes in the model's estimate when one input is "
            "altered. They reflect associations in survey data, not proven "
            "effects, so they are not health advice."
        )
    else:
        st.write("None of the adjustable factors would lower this estimate.")

with tab_save:
    st.download_button(
        "Download this result (CSV)",
        row.assign(risk=p, above_threshold=int(above)).to_csv(index=False),
        file_name="risk_estimate.csv",
        mime="text/csv",
    )
    user = st.session_state.get("user")
    if user:
        if st.button("Save this result to my history"):
            save_result(user, p, above, {k: int(v) for k, v in values.items()})
            st.success("Saved. Open the My History page from the sidebar.")
    else:
        st.info("Sign in from the sidebar to save results to your history.")

with tab_about:
    st.write(
        "The form starts with typical values from the training data. Change "
        "any answer and the estimate updates straight away. The estimate is a "
        "calibrated probability. The screening threshold is a cutoff chosen to "
        "catch about 70% of true cases, which also raises many false alarms. "
        "Sex, age, education and income are inputs because the survey included "
        "them. The Model Results page shows how accuracy differs across groups."
    )
with st.expander("About this estimator"):
    st.markdown(
        "**What it estimates.** The probability that a person with the "
        "entered profile reported diabetes or prediabetes in the survey.\n\n"
        "**How it was built.** Four models were compared with cross-validation. "
        "The best one (XGBoost) was calibrated, and a screening threshold was "
        "chosen on training data to catch about 70% of true cases.\n\n"
        "**What it cannot do.** It cannot diagnose anything, and it describes "
        "associations in US survey data. The Model Results page shows where "
        "accuracy is lower, for example among older adults."
    )