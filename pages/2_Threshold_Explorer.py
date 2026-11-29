import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.auth import sidebar_account  # noqa: E402
from src.evaluate import metrics_at_threshold  # noqa: E402

st.set_page_config(page_title="Threshold explorer", layout="wide")
sidebar_account()

st.title("Threshold explorer")
st.write(
    "A risk model turns a probability into a yes or no flag using a cutoff. "
    "Move the slider to see the trade-off between catching more cases and "
    "raising more false alarms on the held-out test set."
)


@st.cache_data
def load():
    pred = pd.read_csv(ROOT / "reports" / "test_predictions.csv")
    with open(ROOT / "models" / "thresholds.json") as f:
        saved = json.load(f)
    return pred, saved


@st.cache_data
def sweep(y, p):
    grid = np.arange(0.05, 0.60, 0.01)
    return pd.DataFrame([metrics_at_threshold(y, p, t) for t in grid])


pred, saved = load()
y = pred["y_true"].values
p = pred["p_calibrated"].values

thr = st.slider("Decision threshold", 0.05, 0.60,
                float(round(saved["recall70"], 3)), 0.005)
m = metrics_at_threshold(y, p, thr)
flagged = (p >= thr).mean()
alarms_per_hit = m["fp"] / m["tp"] if m["tp"] else float("nan")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Recall (cases caught)", f"{m['recall']:.1%}")
c2.metric("Precision", f"{m['precision']:.1%}")
c3.metric("People flagged", f"{flagged:.1%}")
c4.metric("False alarms per case caught", f"{alarms_per_hit:.1f}")

curve = sweep(y, p)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(curve["threshold"], curve["recall"], label="Recall")
ax.plot(curve["threshold"], curve["precision"], label="Precision")
ax.axvline(thr, color="black", linestyle="--", label="Selected threshold")
ax.axvline(saved["recall70"], color="gray", linestyle=":", label="Project choice")
ax.set_xlabel("Threshold")
ax.legend()
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.caption(
    "Shown on the test set for illustration only. The project's threshold was "
    "chosen on training data before the test set was used."
)