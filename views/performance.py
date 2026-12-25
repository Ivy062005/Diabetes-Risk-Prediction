import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"

st.title("Model performance")
st.caption("Research portal. These pages describe how the model was built and tested.")


@st.cache_data
def load():
    final = pd.read_csv(REP / "final_test_metrics_deduped.csv")
    cv = pd.read_csv(REP / "day2_fold_metrics.csv")
    day1 = pd.read_csv(REP / "day1_cv_comparison_deduped.csv")
    oof = pd.read_csv(REP / "oof_probabilities.csv")
    test = pd.read_csv(REP / "test_predictions.csv")
    with open(ROOT / "models" / "thresholds.json") as f:
        thr = json.load(f)
    return final, cv, day1, oof, test, thr


final, cv, day1, oof, test, thr = load()
ft = final[final.setting == "threshold_free"].iloc[0]
op = final[final.setting == "recall70"].iloc[0]

st.subheader("Final model on the held-out test set")
c = st.columns(4)
c[0].metric("ROC-AUC", f"{ft.roc_auc:.4f}", border=True)
c[1].metric("PR-AUC", f"{ft.pr_auc:.4f}", border=True)
c[2].metric("Brier score", f"{ft.brier:.4f}", border=True)
c[3].metric("Calibration error (ECE)", f"{ft.ece:.4f}", border=True)
c = st.columns(4)
c[0].metric("Recall at screening threshold", f"{op.recall:.3f}", border=True)
c[1].metric("Precision", f"{op.precision:.3f}", border=True)
c[2].metric("F1 score", f"{op.f1:.3f}", border=True)
c[3].metric("Threshold", f"{op.threshold:.4f}", border=True)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Model comparison", "ROC and precision-recall curves", "Confusion matrix", "Explainability"]
)

with tab1:
    t = cv.copy()
    t = t.merge(day1[["model", "brier"]], on="model")
    final_name = thr["model"]
    show = pd.DataFrame({
        "Model": t["model"],
        "ROC-AUC (cross-validation)": [f"{m:.4f} ± {s:.4f}" for m, s in zip(t.roc_auc_mean, t.roc_auc_std)],
        "PR-AUC (cross-validation)": [f"{m:.4f} ± {s:.4f}" for m, s in zip(t.pr_auc_mean, t.pr_auc_std)],
        "Brier score (cross-validation)": t["brier"].round(4),
        "ROC-AUC (test set)": [f"{ft.roc_auc:.4f}" if m == final_name else "not evaluated" for m in t["model"]],
        "PR-AUC (test set)": [f"{ft.pr_auc:.4f}" if m == final_name else "not evaluated" for m in t["model"]],
    })
    st.dataframe(show, hide_index=True)
    st.caption(
        "Cross-validation columns: five-fold stratified cross-validation on the training set, mean ± standard "
        "deviation across folds. Test-set columns: filled only for the selected model, because the test set "
        "was used once."
    )

with tab2:
    y = oof["y_true"].values
    models = [c for c in oof.columns if c != "y_true"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for m in models:
        fpr, tpr, _ = roc_curve(y, oof[m])
        ax[0].plot(fpr, tpr, label=m)
        prec, rec, _ = precision_recall_curve(y, oof[m])
        ax[1].plot(rec, prec, label=m)
    ax[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    ax[1].axhline(y.mean(), color="k", linestyle="--", linewidth=0.8, label="Prevalence")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Out-of-fold predictions on the training set, before calibration.")

with tab3:
    choice = st.radio("Threshold", ["Screening (recall 0.70)", "Balanced (best F1)"], horizontal=True)
    t_use = thr["recall70"] if choice.startswith("Screening") else thr["best_f1"]
    yt, pt = test["y_true"].values, test["p_calibrated"].values
    cm = confusion_matrix(yt, (pt >= t_use).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.set_xlabel("Model output")
    ax.set_ylabel("Survey label")
    ax.set_title(f"Threshold {t_use:.4f}")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    tn, fp, fn, tp = cm.ravel()
    st.markdown(
        f"- **True positives ({tp:,}):** flagged and reported diabetes or prediabetes.\n"
        f"- **False positives ({fp:,}):** flagged but did not report it.\n"
        f"- **False negatives ({fn:,}):** not flagged but did report it.\n"
        f"- **True negatives ({tn:,}):** not flagged and did not report it."
    )

with tab4:
    p_imp = REP / "day4_shap_vs_logreg.csv"
    if p_imp.exists():
        imp = pd.read_csv(p_imp).rename(columns={"Unnamed: 0": "Feature"})
        imp.columns = ["Feature", "Mean |SHAP| (XGBoost)", "|Coefficient| (logistic regression)"]
        st.dataframe(imp.head(12).round(3), hide_index=True)
    c1, c2 = st.columns(2)
    for col, name in ((c1, "day4_shap_bar.png"), (c2, "day4_shap_beeswarm.png")):
        if (REP / name).exists():
            col.image(str(REP / name))
    st.caption("SHAP shows what the model uses. It does not show what causes diabetes.")
