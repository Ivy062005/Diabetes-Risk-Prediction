import streamlit as st

st.title("Dataset and methodology")
st.markdown(
    """
### Data
- CDC Diabetes Health Indicators dataset (BRFSS 2015). 253,680 records, 21 features and one target.
- The target is 0 for no diabetes and 1 for prediabetes or diabetes. Everything is self-reported.
- 24,206 exact duplicate records were removed, leaving 229,474.
- Stratified 80/20 split with seed 42: 183,579 training and 45,895 test records. The positive rate is 15.29% in both.

### Models and selection
- Logistic regression, decision tree, random forest and XGBoost, compared with stratified 5-fold cross-validation on the training set.
- Selection rule fixed in advance: highest mean PR-AUC, unless the lead is under one fold standard deviation, in which case logistic regression is chosen.
- XGBoost was selected (ROC-AUC 0.8160, PR-AUC 0.4351 in cross-validation).

### Calibration and thresholds
- Sigmoid and isotonic calibration were compared with cross-fitting on out-of-fold predictions.
- Two thresholds were chosen on calibrated training predictions: best F1 (0.2428) and recall 0.70 (0.1945).

### Test evaluation
- The test set was used once. ROC-AUC 0.8198, PR-AUC 0.4420, Brier score 0.1047, ECE 0.0055.

### Explanations and checks
- TreeSHAP on a fixed sample of 4,000 test records.
- Stability over ten models trained on different 80% subsamples: mean rank correlation 0.9866 and top-five overlap 1.00.
- Subgroup analysis by sex, age, income and education with 95% bootstrap intervals.

### Application features added after the study
- The "Not sure" range, report categories, recommendations and the PDF were built for the prototype.
  They were not part of the model evaluation and have not been tested with real users.
"""
)
