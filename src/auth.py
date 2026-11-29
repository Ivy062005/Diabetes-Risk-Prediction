import hashlib
import hmac
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from src.style import apply_style

import streamlit as st

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "app_users.db"


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS users "
        "(username TEXT PRIMARY KEY, salt BLOB, pw_hash BLOB)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS history "
        "(id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, ts TEXT, "
        "risk REAL, above INTEGER, inputs TEXT)"
    )
    return conn


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)


def register(username, password):
    username = username.strip().lower()
    if len(username) < 3 or len(password) < 8:
        return False, "Use a username of 3+ characters and a password of 8+ characters."
    with closing(_conn()) as c:
        if c.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            return False, "That username is already taken."
        salt = os.urandom(16)
        c.execute("INSERT INTO users VALUES (?, ?, ?)",
                  (username, salt, _hash(password, salt)))
        c.commit()
    return True, "Account created."


def login(username, password):
    username = username.strip().lower()
    with closing(_conn()) as c:
        row = c.execute(
            "SELECT salt, pw_hash FROM users WHERE username=?", (username,)
        ).fetchone()
    if row is None or not hmac.compare_digest(_hash(password, row[0]), row[1]):
        return False, "Wrong username or password."
    return True, "Signed in."


def save_result(username, risk, above, inputs):
    with closing(_conn()) as c:
        c.execute(
            "INSERT INTO history (username, ts, risk, above, inputs) VALUES (?,?,?,?,?)",
            (username, datetime.now().strftime("%Y-%m-%d %H:%M"),
             float(risk), int(above), json.dumps(inputs)),
        )
        c.commit()


def get_history(username):
    with closing(_conn()) as c:
        return c.execute(
            "SELECT ts, risk, above, inputs FROM history "
            "WHERE username=? ORDER BY id DESC", (username,)
        ).fetchall()


def clear_history(username):
    with closing(_conn()) as c:
        c.execute("DELETE FROM history WHERE username=?", (username,))
        c.commit()


ACCOUNT_CSS = """
<style>
.st-key-accountbox button[data-testid="stBaseButton-segmented_control"] {
    background: #ffffff !important; color: #1e3a8a !important; font-weight: 600;
}
.st-key-accountbox button[data-testid="stBaseButton-segmented_controlActive"] {
    background: #facc15 !important; color: #1e3a8a !important; font-weight: 700;
}
.st-key-accountbox [data-testid="stForm"] * {color: #111827;}
.st-key-accountbox [data-testid="stForm"] button[kind="secondaryFormSubmit"],
.st-key-accountbox [data-testid="stForm"] button {color: #ffffff !important;}
</style>
"""


def sidebar_account():
    """Optional sign in, shown in a coloured box. Call once near the top of every page."""
    apply_style()
    flash = st.session_state.pop("flash", None)
    if flash:
        st.toast(flash)

    user = st.session_state.get("user")
    box = st.sidebar.container(key="accountbox")

    with box:
        st.markdown(ACCOUNT_CSS, unsafe_allow_html=True)
        st.markdown("### Account")

        if user:
            st.markdown(f"Signed in as **{user}**")
            if st.button("Sign out", key="signout_btn"):
                st.session_state["user"] = None
                st.rerun()
            return user

        mode = st.segmented_control(
            "Mode", ["Sign in", "Create account"],
            default="Sign in", key="auth_mode",
            label_visibility="collapsed",
        ) or "Sign in"

        with st.form("auth_form"):
            name = st.text_input("Username", key="auth_user")
            pw = st.text_input("Password", type="password", key="auth_pw")
            go = st.form_submit_button(mode)

        if go:
            ok, msg = register(name, pw) if mode == "Create account" else login(name, pw)
            if ok:
                st.session_state["user"] = name.strip().lower()
                st.session_state["flash"] = msg
                st.rerun()
            else:
                st.toast(msg, icon="⚠️")   # toast shows outside the sidebar, so it is always readable
                st.error(msg)

        st.caption(
            "Optional. Without an account you can use everything, but results "
            "are not saved. Prototype login only. Do not enter real health data."
        )
    return None