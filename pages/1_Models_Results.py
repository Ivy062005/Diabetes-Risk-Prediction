import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.auth import sidebar_account  

REPORTS = ROOT / "reports"

st.set_page_config(page_title="Model results", layout="wide")
sidebar_account()         
st.title("Model results")


def show_table(title, filename):
    st.subheader(title)
    path = REPORTS / filename
    if path.exists():
        st.dataframe(pd.read_csv(path), hide_index=True)
    else:
        st.info(f"{filename} not found.")


def show_image(title, filename):
    st.subheader(title)
    path = REPORTS / filename
    if path.exists():
        st.image(str(path))
    else:
        st.info(f"{filename} not found.")


show_table("Cross-validated comparison (deduplicated training data)",
           "day1_cv_comparison_deduped.csv")
show_table("Calibration before and after", "day3_calibration_metrics.csv")
show_image("Reliability plot", "day3_reliability.png")
show_table("Final test set metrics", "final_test_metrics_deduped.csv")
show_image("Confusion matrix on the test set",
           "final_test_confusion_matrix_deduped.png")
show_image("Global SHAP importance", "day4_shap_bar.png")
show_image("SHAP beeswarm", "day4_shap_beeswarm.png")
show_table("Explanation stability across retrained models",
           "day4_stability_metrics.csv")
show_table("Subgroup performance and calibration", "day5_subgroup_metrics.csv")
show_image("Subgroup ROC-AUC and recall", "day5_subgroup_plot.png")
show_table("SHAP drivers by subgroup", "day5_subgroup_shap_drivers.csv")