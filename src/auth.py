
import hashlib
import hmac
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import streamlit as st


DB_PATH = Path(__file__).resolve().parent.parent / "data" / "app_users.db"


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS users "
        "(username TEXT PRIMARY KEY, salt BLOB, pw_hash BLOB)"
    )
    have = {r[1] for r in conn.execute("PRAGMA table_info(users)")}
    for col in ("created", "consent"):
        if col not in have:
            conn.execute(f"ALTER TABLE users ADD COLUMN {col} TEXT")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS assessments "
        "(id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL, ts TEXT, "
        "point REAL, low REAL, high REAL, category TEXT, payload TEXT)"
    )
    return conn


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)


def register(username, password, consent):
    username = username.strip().lower()
    if not consent:
        return False, "Please tick the box to confirm you understand the notice."
    if len(username) < 3 or len(password) < 8:
        return False, "Use a username of 3 or more characters and a password of 8 or more."
    with closing(_conn()) as c:
        if c.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            return False, "That username is already taken."
        salt = os.urandom(16)
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        c.execute(
            "INSERT INTO users (username, salt, pw_hash, created, consent) VALUES (?,?,?,?,?)",
            (username, salt, _hash(password, salt), now, now),
        )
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


def get_user(username):
    with closing(_conn()) as c:
        row = c.execute(
            "SELECT username, created, consent FROM users WHERE username=?", (username,)
        ).fetchone()
    return None if row is None else {"username": row[0], "created": row[1], "consent": row[2]}


# ---------- assessments ----------
def save_assessment(username, payload):
    with closing(_conn()) as c:
        cur = c.execute(
            "INSERT INTO assessments (username, ts, point, low, high, category, payload) "
            "VALUES (?,?,?,?,?,?,?)",
            (username, payload["ts"], payload["point"], payload["low"], payload["high"],
             payload["category"], json.dumps(payload)),
        )
        c.commit()
        return cur.lastrowid


def list_assessments(username):
    with closing(_conn()) as c:
        rows = c.execute(
            "SELECT id, ts, point, low, high, category FROM assessments "
            "WHERE username=? ORDER BY id DESC", (username,)
        ).fetchall()
    return [dict(zip(["id", "ts", "point", "low", "high", "category"], r)) for r in rows]


def get_assessment(username, assessment_id):
    with closing(_conn()) as c:
        row = c.execute(
            "SELECT payload FROM assessments WHERE id=? AND username=?",
            (assessment_id, username),
        ).fetchone()
    return None if row is None else json.loads(row[0])


def delete_assessment(username, assessment_id):
    with closing(_conn()) as c:
        c.execute("DELETE FROM assessments WHERE id=? AND username=?", (assessment_id, username))
        c.commit()


def clear_assessments(username):
    with closing(_conn()) as c:
        c.execute("DELETE FROM assessments WHERE username=?", (username,))
        c.commit()


def delete_account(username):
    with closing(_conn()) as c:
        c.execute("DELETE FROM assessments WHERE username=?", (username,))
        c.execute("DELETE FROM users WHERE username=?", (username,))
        c.commit()


# ---------- sidebar box ----------
def sidebar_account():
    """Optional sign-in shown in a coloured box. Call once, from app.py."""
    user = st.session_state.get("user")
    box = st.sidebar.container(key="accountbox")
    with box:
        st.markdown("### Account")
        if user:
            st.markdown(f"Signed in as **{user}**")
            if st.button("Sign out"):
                for k in ("user", "last_result", "answers", "step"):
                    st.session_state.pop(k, None)
                st.rerun()
            return user

        mode = st.segmented_control(
            "Mode", ["Sign in", "Create account"], default="Sign in",
            key="auth_mode", label_visibility="collapsed",
        ) or "Sign in"
        with st.form("auth_form"):
            name = st.text_input("Username")
            pw = st.text_input("Password", type="password")
            consent = True
            if mode == "Create account":
                consent = st.checkbox(
                    "I understand this is a research prototype and I will not enter real health data."
                )
            go = st.form_submit_button(mode)
        if go:
            ok, msg = register(name, pw, consent) if mode == "Create account" else login(name, pw)
            if ok:
                st.session_state["user"] = name.strip().lower()
                st.rerun()
            else:
                st.error(msg)
        st.caption("Optional. Without an account everything works, but results are not saved.")
    return None
