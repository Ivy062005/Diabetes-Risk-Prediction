import streamlit as st

from src.risk_engine import APP_NAME

st.title("About this estimator")
st.markdown(
    f"""
**{APP_NAME}** is an explainable diabetes risk screening and awareness tool. It is a research prototype.

**Dataset.** The model was trained on the CDC Diabetes Health Indicators dataset, built from the 2015
Behavioral Risk Factor Surveillance System (BRFSS), a US health survey. After removing exact duplicate
records, 229,474 respondents were used. The answers and the label are self-reported. The label means a
respondent reported prediabetes or diabetes.

**How the model was built.** Four models were compared with cross-validation on a training set. XGBoost was
selected by a rule fixed in advance, its probabilities were calibrated, and it was tested once on a held-out
test set. Explanations come from SHAP.

**Intended use.** To raise awareness and to encourage a conversation with a health professional about
screening. It is not intended to diagnose diabetes, to predict a confirmed future diagnosis, or to guide
decisions about insurance, treatment or access to care.

**What the estimate means.** An estimate of 20% means that among survey respondents with similar answers,
about 20 in 100 reported diabetes or prediabetes. It is a population pattern and not a personal forecast.

**Limitations.**
- One country, one survey year, and self-reported information.
- The model finds associations. It cannot show what causes diabetes.
- Self-rated general health is the strongest signal and partly reflects existing illness.
- Accuracy and error rates differ between age, income and education groups. See the Fairness and Bias page.
- The model has not been tested in a clinical setting or with real users.

**Privacy.** Saved assessments are stored under your account and can be deleted at any time. Please do not
enter real health data in this prototype.

**This is not a medical diagnosis.** Only a clinical evaluation can diagnose diabetes.
"""
)
