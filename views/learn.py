import streamlit as st

st.title("Learn")
st.caption("General educational information. It is not medical advice.")

faq = {
    "What is diabetes?": "Diabetes is a long-term condition in which the body cannot keep blood sugar within a healthy range. Type 2 diabetes is the most common form and is often linked with lifestyle and age.",
    "What is prediabetes?": "Prediabetes means blood sugar is higher than usual but not high enough to be called diabetes. A health professional can tell you whether this applies to you.",
    "How is diabetes diagnosed?": "Diagnosis needs a blood test ordered by a clinician. Common tests are HbA1c, fasting plasma glucose and an oral glucose tolerance test. A clinician interprets the result together with your history. This tool does none of these.",
    "What does this tool estimate?": "It estimates how likely a person with a given set of survey answers is to report diabetes or prediabetes, based on a large US health survey. It is a screening and awareness tool.",
    "What is BMI?": "Body mass index compares weight with height. It is a rough screening measure and does not describe body composition. Healthy ranges can differ between populations, so ask a health professional what is right for you.",
    "What are general healthy habits?": "General health guidance includes regular physical activity, a balanced diet with fruit and vegetables, avoiding tobacco, limiting alcohol, regular sleep and routine check-ups of blood pressure, cholesterol and blood sugar.",
    "When should I speak to a doctor?": "If you have symptoms such as unusual thirst, frequent urination or unexplained weight change, if diabetes runs in your family, or if you are worried about your health, speak to a health professional whatever this tool says.",
}
for q, a in faq.items():
    with st.expander(q):
        st.write(a)
st.info("For personal advice, please consult a qualified healthcare professional.")
