import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.auth import clear_history, get_history, sidebar_account  # noqa: E402

st.set_page_config(page_title="My history", layout="wide")
user = sidebar_account()

st.title("My saved results")
if not user:
    st.info("Sign in from the sidebar to see your saved results.")
    st.stop()

rows = get_history(user)
if not rows:
    st.write("Nothing saved yet. Estimate a risk and use Save and download.")
    st.stop()

df = pd.DataFrame(rows, columns=["Saved at", "Risk", "Above threshold", "Inputs"])
df["Above threshold"] = df["Above threshold"].map({1: "Yes", 0: "No"})
df["Inputs"] = df["Inputs"].apply(lambda s: ", ".join(f"{k}={v}" for k, v in json.loads(s).items()))

chart = df.iloc[::-1].set_index("Saved at")["Risk"]
st.line_chart(chart)

shown = df.copy()
shown["Risk"] = (shown["Risk"] * 100).round(1).astype(str) + "%"
st.dataframe(shown, hide_index=True)

if st.button("Delete all my saved results"):
    clear_history(user)
    st.rerun()