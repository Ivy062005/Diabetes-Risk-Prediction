import streamlit as st

from src.auth import clear_assessments, delete_account, get_user, list_assessments

st.title("My profile")
user = st.session_state.get("user")
if not user:
    st.info("Sign in from the sidebar to see your profile.")
    st.stop()

info = get_user(user) or {}
st.markdown(f"**Username:** {user}")
st.markdown(f"**Account created:** {info.get('created') or 'not recorded'}")
st.markdown(f"**Notice accepted:** {info.get('consent') or 'not recorded'}")
st.markdown(f"**Saved assessments:** {len(list_assessments(user))}")

st.subheader("Privacy notice")
st.markdown(
    "- This is a research prototype. Please do not enter real health data.\n"
    "- Saved assessments hold your answers and the result. Only your account can open them.\n"
    "- Passwords are stored as salted hashes. There is no email verification or password reset.\n"
    "- You can delete your history or your whole account below. Deletion is immediate."
)

st.subheader("Delete my data")
if st.checkbox("Delete all my saved assessments"):
    if st.button("Delete assessments now"):
        clear_assessments(user)
        st.success("Your assessments were deleted.")
typed = st.text_input("To delete your account, type your username")
if st.button("Delete my account", disabled=typed.strip().lower() != user):
    delete_account(user)
    for k in ("user", "last_result", "answers", "step"):
        st.session_state.pop(k, None)
    st.rerun()
