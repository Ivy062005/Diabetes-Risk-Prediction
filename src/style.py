import streamlit as st

SIDEBAR_CSS = """
<style>
/* ---------- sidebar background ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #eff6ff 0%, #dbeafe 100%) !important;
    border-right: 1px solid #bfdbfe;
}

/* ---------- page links styled as buttons ---------- */
[data-testid="stSidebarNav"] a,
[data-testid="stSidebarNavLink"] {
    background: #ffffff !important;
    border: 1px solid #bfdbfe !important;
    border-radius: 10px !important;
    margin: 6px 0 !important;
    padding: 0.55rem 0.9rem !important;
    box-shadow: 0 1px 3px rgba(30, 58, 138, 0.10);
    transition: all 0.15s ease;
}
[data-testid="stSidebarNav"] a *,
[data-testid="stSidebarNavLink"] * {
    color: #1e3a8a !important;
    font-weight: 600 !important;
}
[data-testid="stSidebarNav"] a:hover,
[data-testid="stSidebarNavLink"]:hover {
    background: #dbeafe !important;
    border-color: #60a5fa !important;
    transform: translateX(3px);
}
[data-testid="stSidebarNav"] a[aria-current="page"],
[data-testid="stSidebarNavLink"][aria-current="page"] {
    background: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
    box-shadow: 0 3px 10px rgba(29, 78, 216, 0.35);
}
[data-testid="stSidebarNav"] a[aria-current="page"] *,
[data-testid="stSidebarNavLink"][aria-current="page"] * {
    color: #ffffff !important;
}

/* ---------- account box ---------- */
.st-key-accountbox {
    background: linear-gradient(160deg, #1d4ed8 0%, #1e3a8a 100%);
    border-radius: 14px;
    padding: 1rem 1rem 0.7rem 1rem;
    box-shadow: 0 6px 16px rgba(29, 78, 216, 0.28);
    margin-top: 0.5rem;
}
.st-key-accountbox h3,
.st-key-accountbox p,
.st-key-accountbox label,
.st-key-accountbox span,
.st-key-accountbox [data-testid="stCaptionContainer"] {
    color: #ffffff !important;
}
.st-key-accountbox h3 {padding-top: 0; margin-bottom: 0.4rem;}

/* mode switch (Sign in / Create account) */
.st-key-accountbox button[data-testid="stBaseButton-segmented_control"] {
    background: rgba(255, 255, 255, 0.15) !important;
    border: 1px solid rgba(255, 255, 255, 0.35) !important;
}
.st-key-accountbox button[data-testid="stBaseButton-segmented_controlActive"] {
    background: #ffffff !important;
    border: 1px solid #ffffff !important;
}
.st-key-accountbox button[data-testid="stBaseButton-segmented_controlActive"] * {
    color: #1d4ed8 !important;
    font-weight: 700 !important;
}

/* white card for the form inside the blue box */
.st-key-accountbox [data-testid="stForm"] {
    background: #ffffff;
    border: none;
    border-radius: 10px;
    padding: 0.9rem;
    margin-top: 0.6rem;
}
.st-key-accountbox [data-testid="stForm"] label,
.st-key-accountbox [data-testid="stForm"] p,
.st-key-accountbox [data-testid="stForm"] span {
    color: #0f172a !important;
}
.st-key-accountbox [data-testid="stForm"] button {
    background: #1d4ed8 !important;
    border: none !important;
    width: 100%;
}
.st-key-accountbox [data-testid="stForm"] button * {
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* sign out button (outside the form) */
.st-key-accountbox button[data-testid="stBaseButton-secondary"] {
    background: #ffffff !important;
    border: none !important;
}
.st-key-accountbox button[data-testid="stBaseButton-secondary"] * {
    color: #1d4ed8 !important;
    font-weight: 600 !important;
}

/* BMI helper expander */
section[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #bfdbfe;
    border-radius: 10px;
}
</style>
"""


def apply_style():
    st.markdown(SIDEBAR_CSS, unsafe_allow_html=True)