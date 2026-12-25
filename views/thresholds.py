import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"

st.title("Threshold explorer")
st.write(
    "A risk model turns a probability into a yes or no flag using a cut-off. Move the slider to "
    "see the trade-off between catching more cases and raising more false alarms on the "
    "held-out test set."
)


@st.cache_data
def load():
    test = pd.read_csv(REP / "test_predictions.csv")
    with open(ROOT / "models" / "thresholds.json") as f:
        thr = json.load(f)
    return test["y_true"].values.astype(int), test["p_calibrated"].values, thr


y, p, saved = load()
pos = y == 1


def at(t):
    flagged = p >= t
    tp = int((flagged & pos).sum())
    fp = int((flagged & ~pos).sum())
    return {
        "recall": tp / pos.sum(),
        "precision": tp / max(tp + fp, 1),
        "flagged": flagged.mean(),
        "fp_per_tp": fp / tp if tp else float("nan"),
    }


@st.cache_data
def grid_curves():
    grid = np.round(np.arange(0.02, 0.80, 0.005), 3)
    rows = [at(t) for t in grid]
    return grid, np.array([r["recall"] for r in rows]), np.array([r["precision"] for r in rows])


grid, rec, prec = grid_curves()
hi_sens = float(grid[np.where(rec >= 0.80)[0][-1]]) if (rec >= 0.80).any() else float(grid[0])
hi_prec = float(grid[np.where(prec >= 0.45)[0][0]]) if (prec >= 0.45).any() else 0.40
presets = {
    "Higher sensitivity": hi_sens,
    "Balanced performance": round(saved["best_f1"], 3),
    "Project screening threshold": round(saved["recall70"], 3),
    "Higher precision": hi_prec,
}

st.session_state.setdefault("thr", round(saved["recall70"], 3))


def set_thr(v):
    st.session_state["thr"] = v


st.markdown("**Illustrative presets** (not medically recommended screening settings)")
cols = st.columns(len(presets))
for col, (name, v) in zip(cols, presets.items()):
    col.button(f"{name} ({v:.3f})", on_click=set_thr, args=(v,), use_container_width=True)

thr = st.slider("Decision threshold", 0.05, 0.60, step=0.005, key="thr")
m = at(thr)
c = st.columns(4)
c[0].metric("Recall (cases caught)", f"{m['recall']:.1%}", border=True)
c[1].metric("Precision", f"{m['precision']:.1%}", border=True)
c[2].metric("People flagged", f"{m['flagged']:.1%}", border=True)
c[3].metric("False alarms per case caught", f"{m['fp_per_tp']:.1f}", border=True)

with st.expander("What do these numbers mean?"):
    st.markdown(
        "- **Recall:** out of all people who reported diabetes or prediabetes, how many the model flagged.\n"
        "- **Precision:** out of all people flagged, how many actually reported it.\n"
        "- **People flagged:** the share of everyone tested who is above the cut-off.\n"
        "- **False alarms per case caught:** people flagged who did not report diabetes or prediabetes, "
        "for every person correctly flagged."
    )

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(grid, rec, label="Recall")
ax.plot(grid, prec, label="Precision")
ax.axvline(thr, color="black", linestyle="--", label="Selected")
ax.axvline(saved["recall70"], color="gray", linestyle=":", label="Project choice")
ax.set_xlabel("Threshold")
ax.legend()
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Comparison table")
rows = []
for t in sorted({0.10, 0.20, 0.30, 0.40, round(saved["best_f1"], 3), round(saved["recall70"], 3)}):
    r = at(t)
    rows.append({"Threshold": t, "Recall": f"{r['recall']:.1%}", "Precision": f"{r['precision']:.1%}",
                 "Flagged": f"{r['flagged']:.1%}"})
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.caption(
    "All values are calculated from the held-out test predictions. They are shown for illustration. "
    "The project threshold was chosen on training data before the test set was used."
)
