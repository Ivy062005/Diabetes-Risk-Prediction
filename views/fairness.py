from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

REP = Path(__file__).resolve().parent.parent / "reports"

st.title("Fairness and bias analysis")
st.write(
    "The same model and the same threshold were applied to every group on the held-out test set. "
    "Groups are defined from one attribute at a time."
)

df = pd.read_csv(REP / "day5_subgroup_metrics.csv")
df["label"] = df["attribute"] + ": " + df["group"]

lo = df.loc[df.roc_auc.idxmin()]
hi = df.loc[df.roc_auc.idxmax()]
r_lo = df.loc[df.recall.idxmin()]
r_hi = df.loc[df.recall.idxmax()]
st.markdown(
    f"- **Ranking quality** ranges from ROC-AUC {lo.roc_auc:.3f} ({lo.label}) to {hi.roc_auc:.3f} ({hi.label}).\n"
    f"- **Recall at the screening threshold** ranges from {r_lo.recall:.3f} ({r_lo.label}) to "
    f"{r_hi.recall:.3f} ({r_hi.label}).\n"
    f"- **Calibration** stays close in every group: the largest calibration error is "
    f"{df.ece.max():.4f} ({df.loc[df.ece.idxmax()].label}).\n"
    f"- Calibration within groups does not give equal error rates, because base rates differ."
)

attr = st.selectbox("Attribute", ["All"] + list(df.attribute.unique()))
sub = df if attr == "All" else df[df.attribute == attr]

fig, ax = plt.subplots(1, 3, figsize=(12, 0.45 * len(sub) + 1.6), sharey=True)
y = range(len(sub))[::-1]
ax[0].errorbar(sub.roc_auc, list(y),
               xerr=[sub.roc_auc - sub.auc_ci_low, sub.auc_ci_high - sub.roc_auc], fmt="o", capsize=3)
ax[0].set_title("ROC-AUC (95% interval)")
ax[1].scatter(sub.recall, list(y))
ax[1].axvline(0.70, color="k", linestyle="--", linewidth=0.8)
ax[1].set_title("Recall at screening threshold")
ax[2].scatter(sub.fpr, list(y))
ax[2].set_title("False positive rate")
ax[0].set_yticks(list(y))
ax[0].set_yticklabels(sub.label)
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Table")
cols = ["label", "n", "prevalence", "mean_pred", "ece", "roc_auc", "flag_rate", "recall", "precision", "fpr"]
st.dataframe(sub[cols].rename(columns={"label": "Group"}).round(4), hide_index=True)

drv = REP / "day5_subgroup_shap_drivers.csv"
if drv.exists():
    st.subheader("Leading explanation features by group")
    st.dataframe(pd.read_csv(drv), hide_index=True)
st.caption(
    "Groups are analysed one attribute at a time. Small groups have wide intervals. "
    "A fairness correction was not applied in this project."
)
