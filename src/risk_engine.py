"""Prediction logic for the application, kept apart from the user interface.

Nothing in this file retrains or changes the model. It loads the saved
calibrated model, scores answers, and turns the result into plain information.
"""
import itertools
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.app_utils import FEATURE_SPECS
from src.calibration import CalibratedModel  # noqa: F401  (needed to load the saved model)

ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "Diabetes Risk Estimator"  # placeholder name, change it in this one place
UNSURE = "?"
UNSURE_ALLOWED = []  # Not sure is switched off in the interface. The engine can still score ranges.
HIGH_BAND = 0.40  # illustrative upper band, not a clinical cut-off
BMI_PLAUSIBLE = (15, 50)

CAT_LOW = "Low risk signal"
CAT_HIGH = "Possible risk"
CAT_MUCH = "Higher risk: please consult a doctor"
CAT_DEPENDS = "Result is uncertain"

# accent colour, text colour, background colour
TONES = {
    "low": ("#2A9D8F", "#1c7a6f", "#E8F6F4"),
    "mid": ("#E8A23A", "#8a5a00", "#FFF4E0"),
    "high": ("#D9480F", "#b4380a", "#FDECE4"),
    "dep": ("#64748b", "#475569", "#EEF2F6"),
}

VERDICTS = {
    CAT_LOW: {
        "tone": "low", "icon": "&#10004;", "headline": "No strong risk signal",
        "message": "Your answers do not show a strong risk signal for diabetes. This does not rule diabetes out, so keep up regular check-ups and healthy habits.",
    },
    CAT_HIGH: {
        "tone": "mid", "icon": "!", "headline": "Diabetes is possible",
        "message": "Your answers show some risk signals that are more common in people with diabetes or prediabetes. Consider a check-up and ask a doctor whether a blood sugar test is right for you.",
    },
    CAT_MUCH: {
        "tone": "high", "icon": "&#9888;", "headline": "Potential risk: please consult a doctor",
        "message": "Your answers match a pattern that is common among people with diabetes or prediabetes in the survey data. Please talk to a doctor and ask about a blood sugar test. This is not a diagnosis.",
    },
    CAT_DEPENDS: {
        "tone": "dep", "icon": "?", "headline": "Result is uncertain",
        "message": "The estimate falls on both sides of the screening threshold. Please talk to a health professional about your answers.",
    },
}


def verdict_of(category):
    return VERDICTS.get(category, VERDICTS[CAT_DEPENDS])

STEPS = [
    ("Health conditions", "Let's understand your health",
     ["HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack"]),
    ("General health", "How have you been feeling?",
     ["GenHlth", "MentHlth", "PhysHlth", "DiffWalk"]),
    ("Lifestyle and access", "Daily habits and health care access",
     ["PhysActivity", "Fruits", "Veggies", "Smoker", "HvyAlcoholConsump",
      "AnyHealthcare", "NoDocbcCost"]),
    ("Personal details", "A few details about you",
     ["Sex", "Age", "BMI", "Education", "Income"]),
]

NOTES = {
    "GenHlth": "Self-rated general health is the strongest single signal in the survey data. It partly reflects health problems a person already has.",
    "HighBP": "Reported high blood pressure often appears together with diabetes in the survey data.",
    "BMI": "Higher body mass index goes with a higher estimate in the survey data.",
    "Age": "Older age groups report diabetes or prediabetes more often in the survey data.",
    "HighChol": "Reported high cholesterol often appears together with diabetes in the survey data.",
    "Sex": "The survey shows different reporting rates for men and women. This is a population pattern and not a personal prediction.",
    "Income": "Income is linked with the estimate in the survey data. It reflects social and economic conditions and not biology.",
    "Education": "Education level is linked with the estimate in the survey data. It reflects social conditions and not biology.",
    "MentHlth": "Days of poor mental health have a small link with the estimate in the survey data.",
    "PhysHlth": "Days of poor physical health have a small link with the estimate in the survey data.",
    "CholCheck": "People without a recent cholesterol check have had fewer chances to be told about diabetes, so this answer partly reflects contact with health services.",
    "HeartDiseaseorAttack": "Reported heart disease often appears together with diabetes in the survey data.",
    "HvyAlcoholConsump": "In this survey, heavy drinkers reported diabetes less often. This is a reporting pattern and not a health benefit.",
    "DiffWalk": "Difficulty walking is linked with a higher estimate in the survey data.",
    "Stroke": "A history of stroke is linked with a higher estimate in the survey data.",
    "Smoker": "Smoking has a small link with the estimate once the other answers are known.",
    "PhysActivity": "Physical activity has a small link with the estimate once the other answers are known.",
    "Fruits": "Fruit intake has a very small link with the estimate.",
    "Veggies": "Vegetable intake has a very small link with the estimate.",
    "AnyHealthcare": "Health care coverage has a very small link with the estimate.",
    "NoDocbcCost": "Skipping a doctor visit because of cost has a very small link with the estimate.",
}


def label_of(name):
    spec = FEATURE_SPECS.get(name)
    return spec["label"] if spec else name


def show_answer(name, value):
    if value == UNSURE:
        return "Not sure"
    spec = FEATURE_SPECS.get(name)
    if spec is None:
        return str(value)
    if spec["kind"] == "yesno":
        return "Yes" if value == 1 else "No"
    if spec["kind"] == "choice":
        return str(spec["options"].get(value, value))
    return str(value)


class Engine:
    def __init__(self):
        import shap  # imported here so tests can run without it

        self.model = joblib.load(ROOT / "models" / "final_calibrated.joblib")
        self.cols = joblib.load(ROOT / "models" / "feature_names.joblib")
        with open(ROOT / "models" / "thresholds.json") as f:
            t = json.load(f)
        self.thr = float(t["recall70"])
        self.thr_f1 = float(t["best_f1"])
        with open(ROOT / "models" / "feature_stats.json") as f:
            self.stats = json.load(f)
        self.prevalence = float(self.stats["_meta"]["prevalence"])
        self.explainer = shap.TreeExplainer(self.model.base)
        test = pd.read_csv(ROOT / "reports" / "test_predictions.csv")
        self.test_p = np.sort(test["p_calibrated"].values)
        self.n_test = len(test)
        self.bands = self._bands(test)

    def _bands(self, test):
        p = test["p_calibrated"].values
        y = test["y_true"].values
        edges = [(CAT_LOW, 0.0, self.thr), (CAT_HIGH, self.thr, HIGH_BAND), (CAT_MUCH, HIGH_BAND, 1.01)]
        out = {}
        for name, lo, hi in edges:
            m = (p >= lo) & (p < hi)
            out[name] = {
                "share": float(m.mean()),
                "n": int(m.sum()),
                "observed": float(y[m].mean()) if m.any() else None,
            }
        return out

    def category_of(self, p):
        if p < self.thr:
            return CAT_LOW
        if p < HIGH_BAND:
            return CAT_HIGH
        return CAT_MUCH

    def assess(self, answers):
        missing = [c for c in self.cols if answers.get(c) is None]
        if missing:
            raise ValueError("Unanswered questions: " + ", ".join(missing))
        unsure = [c for c in self.cols if answers[c] == UNSURE]
        base = {c: (0 if answers[c] == UNSURE else answers[c]) for c in self.cols}

        combos = []
        for combo in itertools.product([0, 1], repeat=len(unsure)):
            row = dict(base)
            row.update(zip(unsure, combo))
            combos.append(row)
        probs = self.model.predict_proba(pd.DataFrame(combos, columns=self.cols))[:, 1]
        point_row = pd.DataFrame([base], columns=self.cols)
        point = float(self.model.predict_proba(point_row)[0, 1])
        low, high = float(probs.min()), float(probs.max())

        cl, ch = self.category_of(low), self.category_of(high)
        category = cl if cl == ch else CAT_DEPENDS

        sv = np.asarray(self.explainer.shap_values(point_row))[0]
        order = np.argsort(-np.abs(sv))
        factors = []
        for i in order[:3]:
            name = self.cols[i]
            factors.append({
                "feature": name,
                "label": label_of(name),
                "answer": show_answer(name, answers[name]) + (" (treated as No)" if answers[name] == UNSURE else ""),
                "shap": float(sv[i]),
                "direction": "higher" if sv[i] > 0 else "lower",
            })

        flags = []
        bmi = answers.get("BMI")
        if bmi is not None and not (BMI_PLAUSIBLE[0] <= bmi <= BMI_PLAUSIBLE[1]):
            flags.append(
                f"The BMI you entered ({bmi}) is outside the range of {BMI_PLAUSIBLE[0]} to "
                f"{BMI_PLAUSIBLE[1]} where most training records lie, so the estimate may be less dependable."
            )
        if unsure:
            flags.append(
                "You answered Not sure to "
                + ", ".join(label_of(u).lower() for u in unsure)
                + ". The estimate is shown as a range that covers every possible combination of those answers."
            )

        return {
            "version": 1,
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "answers": {c: answers[c] for c in self.cols},
            "point": point, "low": low, "high": high,
            "unsure": unsure,
            "category": category,
            "threshold": self.thr,
            "percentile": float(np.searchsorted(self.test_p, point) / len(self.test_p) * 100),
            "n_test": self.n_test,
            "prevalence": self.prevalence,
            "band": self.bands.get(category),
            "factors": factors,
            "shap_all": {self.cols[i]: float(sv[i]) for i in range(len(self.cols))},
            "base_value": float(np.ravel(self.explainer.expected_value)[0]),
            "flags": flags,
        }


_ENGINE = None


def get_engine():
    """Load the model once per server process."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Engine()
    return _ENGINE


# ---------- plain-language content ----------
def recommendations(a):
    """General educational suggestions chosen from the answers.

    They are not medical advice and do not promise a lower risk.
    """
    recs = []
    if a.get("PhysActivity") == 0:
        recs.append(("Physical activity",
                     "You reported no physical activity in the past 30 days. General health guidance for adults, such as the World Health Organization's, suggests regular moderate activity like brisk walking. Starting slowly is sensible, and a health professional can advise if you have a medical condition."))
    else:
        recs.append(("Physical activity",
                     "You reported being physically active. Keeping a regular routine is part of general health advice."))
    if a.get("Fruits") == 0 or a.get("Veggies") == 0:
        recs.append(("Healthy eating",
                     "You reported eating fruit or vegetables less than once a day. Many dietary guidelines encourage including both in daily meals. A dietitian can give advice that suits your needs."))
    else:
        recs.append(("Healthy eating",
                     "You reported eating fruit and vegetables daily. Balanced meals are part of general health advice."))
    bmi = a.get("BMI")
    if isinstance(bmi, (int, float)):
        if bmi >= 25:
            recs.append(("Weight management",
                         f"Your BMI of {bmi} is in the range usually described as overweight or higher. BMI is only a rough screening measure and its cut-offs can differ between populations. A doctor or dietitian can discuss what a healthy weight means for you."))
        elif bmi < 18.5:
            recs.append(("Weight management",
                         f"Your BMI of {bmi} is below the usual healthy range. A health professional can check whether this needs attention."))
        else:
            recs.append(("Weight management",
                         f"Your BMI of {bmi} is in the usual healthy range."))
    if a.get("Smoker") == 1:
        recs.append(("Smoking",
                     "You reported smoking at least 100 cigarettes in your lifetime. Stopping smoking is widely advised for general health, and support services are available through health professionals."))
    if a.get("HvyAlcoholConsump") == 1:
        recs.append(("Alcohol",
                     "You reported heavy alcohol consumption. Reducing heavy drinking is widely advised for general health."))
    recs.append(("Sleep",
                 "This tool did not ask about sleep, so the estimate does not use it. Regular sleep is part of general health advice."))
    checkup = "Routine health check-ups are a good way to keep track of blood pressure, cholesterol and blood sugar."
    if a.get("HighBP") in (1, UNSURE) or a.get("HighChol") in (1, UNSURE):
        checkup += " You reported high blood pressure or cholesterol, or were not sure. Having these checked and followed up is worthwhile."
    if a.get("CholCheck") == 0:
        checkup += " You have not had a cholesterol check in the last 5 years, so you may wish to ask about one."
    if a.get("NoDocbcCost") == 1:
        checkup += " You reported skipping a doctor visit because of cost. Community clinics or public health programmes in your area may offer lower-cost options."
    recs.append(("Routine check-ups", checkup))
    return recs


def next_steps(category):
    common = [
        "Only a clinical evaluation can tell whether someone has diabetes or prediabetes. This tool cannot.",
        "A doctor may recommend a blood test such as HbA1c or fasting plasma glucose, depending on your situation.",
        "You can download the report from this application and share it with your doctor if you wish.",
    ]
    if category == CAT_LOW:
        lead = "Your answers do not show a strong risk signal. That does not rule anything out. If you have symptoms such as unusual thirst, frequent urination or unexplained weight change, or a family history of diabetes, speak to a health professional whatever this result says."
    elif category == CAT_HIGH:
        lead = "Your answers show some risk signals. Consider booking a routine check-up and asking whether a blood sugar test is appropriate for you."
    elif category == CAT_MUCH:
        lead = "Please consult a doctor and ask about a blood sugar test. A blood test ordered by a doctor is how diabetes or prediabetes is confirmed or ruled out."
    else:
        lead = "Your estimate could fall on either side of the screening threshold. Please talk to a health professional about your answers."
    return [lead] + common
