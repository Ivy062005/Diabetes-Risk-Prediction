# Diabetes Risk Estimator: Explainable Diabetes Risk Screening

An explainable machine learning tool that estimates how likely a person is to report diabetes or
prediabetes from 21 survey answers. It is built on the CDC BRFSS 2015 health survey and goes beyond a
single accuracy score: the probabilities are calibrated, the explanations are tested for stability and
the model is checked across age, sex, income and education groups.

**This is a research prototype and not a medical device. It does not diagnose diabetes.**

![Assessment](docs/screenshots/assessment.png)
![Risk report](docs/screenshots/report.png)

## What it does

- Guided four-step health assessment. Where a person is unsure about a health condition they can answer
  Not sure. The app then shows a range of possible estimates instead of guessing.
- Calibrated probability with a plain-language list of the top factors and a SHAP waterfall.
- Downloadable PDF report. Optional account to save assessments, compare two of them and delete them.
- Research portal with model comparison, calibration, a threshold explorer and a fairness analysis.

## Results

Held-out test set of 45,895 respondents. The test set was used once.

| Measure | Value |
|---|---|
| ROC-AUC | 0.8198 |
| PR-AUC | 0.4420 |
| Brier score | 0.1047 |
| Calibration error (ECE) | 0.0055 |
| Recall at the screening threshold (0.1945) | 0.737 |
| Precision at the screening threshold | 0.340 |

Other findings:

- XGBoost was selected by a rule fixed before looking at results. Logistic regression came within 0.010 ROC-AUC.
- SHAP explanations were stable over ten retrained models (mean rank correlation 0.9866, top-five overlap 1.00).
- The same five features lead in every demographic group. Error rates still differ: recall at one global
  threshold ranges from 0.28 for ages 18-39 to 0.87 for adults without a high school education.

## How it was built

1. Remove exact duplicates, split 80/20 with stratification and save the split.
2. Compare logistic regression, decision tree, random forest and XGBoost with 5-fold cross-validation.
3. Calibrate the chosen model and set two decision thresholds on training data only.
4. Evaluate once on the test set.
5. Explain with SHAP, test stability and analyse subgroups.
6. Package the model in a Streamlit application.

## Tech stack

Python 3.13, scikit-learn, XGBoost, SHAP, pandas, matplotlib, Streamlit, SQLite and ReportLab.

## Run it locally

```
pip install -r requirements.txt
python -m streamlit run app.py
```

To reproduce the analysis, place the CDC dataset at `data/diabetes.csv` and run the scripts in
`notebooks/` in numeric order. Run the tests with `python -m pytest -q`.

## Project structure

```
app.py            Streamlit entry point and navigation
views/            Patient portal and research portal pages
src/              Data, models, calibration, explanation, subgroup, auth and report code
notebooks/        Numbered analysis scripts
models/           Saved calibrated model and settings
reports/          Result tables and figures
tests/            Checks for the application logic
```

## Responsible use and limitations

- One country, one survey year and self-reported answers. The label means a respondent reported
  prediabetes or diabetes.
- The model finds associations. SHAP shows what the model uses and not what causes diabetes.
- Self-rated general health is the strongest signal and partly reflects existing illness.
- One threshold gives different recall and false alarm rates across groups.
- The sign-in is a demonstration and has no password reset, email verification or rate limiting.
  Please do not enter real health data.

## Data

CDC Diabetes Health Indicators dataset (BRFSS 2015). The data is public and is not included in this repository.

## Author

Your name, your degree and your college. Add links to your report and your profile here.
