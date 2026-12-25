import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"

st.title("Model calibration")
st.write(
    "A model is calibrated when a predicted 20% matches about 20 in 100 similar people. "
    "This page compares the uncalibrated model with two correction methods."
)

cal = pd.read_csv(REP / "day3_calibration_metrics.csv")
test = pd.read_csv(REP / "test_predictions.csv")
with open(ROOT / "models" / "thresholds.json") as f:
    chosen = json.load(f)["method"]

st.subheader("Out-of-fold comparison on the training set")
st.dataframe(cal, hide_index=True)

u = cal[cal.version == "uncalibrated"].iloc[0]
i = cal[cal.version == "isotonic"].iloc[0]
s = cal[cal.version == "sigmoid"].iloc[0]
st.subheader("How the method was judged")
st.markdown(
    f"The methods were compared on several criteria together and not on one metric.\n\n"
    f"- **Brier score:** uncalibrated {u.brier:.5f}, sigmoid {s.brier:.5f}, isotonic {i.brier:.5f}. "
    f"The differences are in the fifth decimal place.\n"
    f"- **Calibration error (ECE):** uncalibrated {u.ece:.5f}, sigmoid {s.ece:.5f}, isotonic {i.ece:.5f}.\n"
    f"- **Ranking quality:** isotonic changes ROC-AUC by {i.roc_auc - u.roc_auc:+.5f} and PR-AUC by "
    f"{i.pr_auc - u.pr_auc:+.5f}, because a step function creates ties.\n"
    f"- **Reliability plot:** all three curves lie close to the diagonal.\n\n"
    f"The method stored with the final model is **{chosen}**, chosen by the lowest Brier score under a rule "
    f"fixed before the comparison. The practical difference between methods is small, because the base model "
    f"was already well calibrated."
)

st.subheader("Reliability plot on the test set")
frac, mean_pred = calibration_curve(test["y_true"], test["p_calibrated"], n_bins=10, strategy="quantile")
fig, ax = plt.subplots(figsize=(4.6, 4.6))
ax.plot(mean_pred, frac, marker="o", label="Final calibrated model")
ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
ax.set(xlabel="Mean predicted probability", ylabel="Observed fraction of positives")
ax.legend()
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)
if (REP / "day3_reliability.png").exists():
    st.image(str(REP / "day3_reliability.png"), caption="Out-of-fold reliability plot (training set)", width=420)
