import streamlit as st

NAVY = "#173B67"
BLUE = "#2878B8"
TEAL = "#2A9D8F"
BG = "#F3F7FA"
WARN = "#E8A23A"

CSS = """
<style>
.stApp {background: linear-gradient(180deg, #E4EEF8 0%, #F3F7FA 380px);}
.block-container {max-width: 1150px; padding-top: 5rem;}
h1, h2, h3, h4 {color: #173B67;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {background: #ffffff !important; border-right: 1px solid #dbe5ee;}
[data-testid="stSidebarNav"] a, [data-testid="stSidebarNavLink"] {
    border-radius: 8px !important; margin: 2px 0 !important; padding: 0.4rem 0.7rem !important;
    transition: background 0.15s ease;
}
[data-testid="stSidebarNav"] a *, [data-testid="stSidebarNavLink"] * {color: #173B67 !important; font-weight: 500 !important;}
[data-testid="stSidebarNav"] a:hover, [data-testid="stSidebarNavLink"]:hover {background: #e8f0f8 !important;}
[data-testid="stSidebarNav"] a[aria-current="page"], [data-testid="stSidebarNavLink"][aria-current="page"] {background: #173B67 !important;}
[data-testid="stSidebarNav"] a[aria-current="page"] *, [data-testid="stSidebarNavLink"][aria-current="page"] * {color: #ffffff !important;}
[data-testid="stNavSectionHeader"] {color: #2878B8 !important; font-weight: 700 !important;}

/* ---------- account box ---------- */
.st-key-accountbox {
    background: linear-gradient(160deg, #2878B8 0%, #173B67 100%); border-radius: 14px;
    padding: 1rem 1rem 0.7rem 1rem; box-shadow: 0 6px 16px rgba(23, 59, 103, 0.25); margin-top: 0.8rem;
}
.st-key-accountbox h3, .st-key-accountbox p, .st-key-accountbox label, .st-key-accountbox span,
.st-key-accountbox [data-testid="stCaptionContainer"] {color: #ffffff !important;}
.st-key-accountbox h3 {padding-top: 0; margin-bottom: 0.4rem;}
.st-key-accountbox button[data-testid="stBaseButton-segmented_control"] {
    background: rgba(255,255,255,0.15) !important; border: 1px solid rgba(255,255,255,0.35) !important;}
.st-key-accountbox button[data-testid="stBaseButton-segmented_controlActive"] {
    background: #ffffff !important; border: 1px solid #ffffff !important;}
.st-key-accountbox button[data-testid="stBaseButton-segmented_controlActive"] * {color: #173B67 !important; font-weight: 700 !important;}
.st-key-accountbox [data-testid="stForm"] {background: #ffffff; border: none; border-radius: 10px; padding: 0.9rem; margin-top: 0.6rem;}
.st-key-accountbox [data-testid="stForm"] label, .st-key-accountbox [data-testid="stForm"] p,
.st-key-accountbox [data-testid="stForm"] span {color: #0f172a !important;}
.st-key-accountbox [data-testid="stForm"] button {background: #173B67 !important; border: none !important; width: 100%;}
.st-key-accountbox [data-testid="stForm"] button * {color: #ffffff !important; font-weight: 600 !important;}
.st-key-accountbox button[data-testid="stBaseButton-secondary"] {background: #ffffff !important; border: none !important;}
.st-key-accountbox button[data-testid="stBaseButton-secondary"] * {color: #173B67 !important; font-weight: 600 !important;}

/* ---------- buttons and answer controls in the main area ---------- */
[data-testid="stMain"] button[data-testid="stBaseButton-segmented_controlActive"] {background: #2878B8 !important; border-color: #2878B8 !important;}
[data-testid="stMain"] button[data-testid="stBaseButton-segmented_controlActive"] * {color: #ffffff !important; font-weight: 600 !important;}
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] {
    background: #2A9D8F !important; border-color: #2A9D8F !important; border-radius: 10px !important; font-weight: 600 !important;}
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] * {color: #ffffff !important;}
[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover {background: #23867a !important;}
[data-testid="stMain"] div[data-testid="stVerticalBlockBorderWrapper"] {background: #ffffff; border-radius: 14px; border-color: #d3e0ec;}

/* ---------- hero and tiles ---------- */
.gi-hero {
    background: linear-gradient(120deg, #173B67 0%, #2878B8 62%, #2A9D8F 100%); border-radius: 20px;
    padding: 2.2rem 2.4rem; margin-bottom: 1.2rem; box-shadow: 0 10px 26px rgba(23, 59, 103, 0.22);
}
.gi-hero h1 {color: #ffffff !important; margin: 0 0 0.5rem 0; font-size: 2.3rem; padding: 0;}
.gi-hero p {color: #e3eefa; margin: 0; font-size: 1.08rem; max-width: 46rem;}
.gi-tiles {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-bottom: 1.3rem;}
.gi-tile {background: #ffffff; border-radius: 14px; padding: 1rem 1.2rem; border-top: 6px solid var(--c);
          box-shadow: 0 3px 10px rgba(23, 59, 103, 0.08);}
.gi-tile b {color: #173B67; font-size: 1.02rem;}
.gi-tile p {color: #475569; margin: 0.35rem 0 0 0; font-size: 0.92rem;}

/* ---------- stepper and tips ---------- */
.gi-stepper {display: flex; gap: 0.5rem; margin: 0.2rem 0 1.2rem 0;}
.gi-step {flex: 1; text-align: center; padding: 0.6rem 0.3rem; border-radius: 10px; font-size: 0.86rem;
          font-weight: 600; background: #dfe9f3; color: #5b6b7b;}
.gi-step.done {background: #2A9D8F; color: #ffffff;}
.gi-step.now {background: #173B67; color: #ffffff; box-shadow: 0 4px 12px rgba(23, 59, 103, 0.3);}
.gi-tip {background: linear-gradient(160deg, #E8F6F4, #EAF1F8); border-left: 6px solid #2A9D8F;
         border-radius: 14px; padding: 1.1rem 1.2rem; color: #1f3a57;}
.gi-tip b {color: #173B67;}

/* ---------- cards ---------- */
.gi-card {background: #ffffff; border: 1px solid #dbe5ee; border-radius: 14px; padding: 1.2rem 1.4rem;
          box-shadow: 0 2px 8px rgba(23, 59, 103, 0.06); margin-bottom: 1rem;}
.gi-label {font-size: 0.82rem; color: #5b6b7b; text-transform: uppercase; letter-spacing: 0.04em;}
.gi-value {font-size: 2.6rem; font-weight: 700; color: #173B67; line-height: 1.15;}

/* ---------- verdict and gauge ---------- */
.gi-verdict {border-radius: 18px; padding: 1.4rem 1.7rem 1.2rem 1.7rem; margin-bottom: 1.1rem;
             border-left: 12px solid var(--c); background: var(--bg); box-shadow: 0 6px 18px rgba(23, 59, 103, 0.1);}
.gi-vtop {display: flex; align-items: center; gap: 0.9rem;}
.gi-vicon {display: inline-flex; align-items: center; justify-content: center; width: 2.6rem; height: 2.6rem;
           border-radius: 50%; background: var(--c); color: #ffffff; font-weight: 800; font-size: 1.3rem;}
.gi-vhead {font-size: 1.65rem; font-weight: 800; color: var(--t); line-height: 1.2;}
.gi-vmsg {color: #1f2d3d; font-size: 1.04rem; margin: 0.7rem 0 0.2rem 0;}
.gi-est {display: flex; align-items: baseline; gap: 0.7rem; margin-top: 0.9rem;}
.gi-est .n {font-size: 2.2rem; font-weight: 800; color: #173B67;}
.gi-est .t {color: #5b6b7b; font-size: 0.9rem;}
.gi-gauge {position: relative; display: flex; height: 16px; margin: 2.4rem 0 0.3rem 0;}
.gi-gauge .seg {height: 100%;}
.gi-gauge .seg:first-child {border-radius: 8px 0 0 8px;}
.gi-gauge .seg:nth-child(3) {border-radius: 0 8px 8px 0;}
.gi-pin {position: absolute; top: -10px; width: 4px; height: 36px; background: #173B67; border-radius: 2px; transform: translateX(-50%);}
.gi-pin span {position: absolute; top: -26px; left: 50%; transform: translateX(-50%); background: #173B67; color: #ffffff;
              padding: 2px 9px; border-radius: 6px; font-size: 0.82rem; font-weight: 700; white-space: nowrap;}
.gi-scale {display: flex; justify-content: space-between; font-size: 0.78rem; color: #5b6b7b;}
.gi-chip {display: inline-block; padding: 0.22rem 0.7rem; border-radius: 999px; font-weight: 700; font-size: 0.8rem; margin-bottom: 0.3rem;}
.gi-up {background: #FDECE4; color: #b4380a;}
.gi-down {background: #E8F6F4; color: #1c7a6f;}
.gi-rec {border-left: 6px solid var(--c); background: #ffffff; border-radius: 12px; padding: 0.8rem 1.1rem;
         margin-bottom: 0.7rem; box-shadow: 0 2px 8px rgba(23, 59, 103, 0.06);}
.gi-rec b {color: #173B67;}
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)
