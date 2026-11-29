def yn(label, help_text=None):
    return {"kind": "yesno", "label": label, "help": help_text}


AGE_OPTIONS = {
    1: "18 to 24", 2: "25 to 29", 3: "30 to 34", 4: "35 to 39",
    5: "40 to 44", 6: "45 to 49", 7: "50 to 54", 8: "55 to 59",
    9: "60 to 64", 10: "65 to 69", 11: "70 to 74", 12: "75 to 79",
    13: "80 or older",
}

FEATURE_SPECS = {
    "HighBP": yn("High blood pressure"),
    "HighChol": yn("High cholesterol"),
    "CholCheck": yn("Cholesterol checked in the last 5 years"),
    "BMI": {"kind": "number", "label": "Body mass index (BMI)", "min": 12, "max": 98},
    "Smoker": yn("Smoked at least 100 cigarettes in lifetime"),
    "Stroke": yn("Ever had a stroke"),
    "HeartDiseaseorAttack": yn("Coronary heart disease or heart attack"),
    "PhysActivity": yn("Physical activity in the past 30 days"),
    "Fruits": yn("Eats fruit at least once a day"),
    "Veggies": yn("Eats vegetables at least once a day"),
    "HvyAlcoholConsump": yn("Heavy alcohol consumption"),
    "AnyHealthcare": yn("Has any health care coverage"),
    "NoDocbcCost": yn("Could not see a doctor in the past year because of cost"),
    "GenHlth": {
        "kind": "choice", "label": "General health (self rated)",
        "options": {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
    },
    "MentHlth": {"kind": "number", "label": "Days of poor mental health (past 30)", "min": 0, "max": 30},
    "PhysHlth": {"kind": "number", "label": "Days of poor physical health (past 30)", "min": 0, "max": 30},
    "DiffWalk": yn("Serious difficulty walking or climbing stairs"),
    "Sex": {"kind": "choice", "label": "Sex", "options": {0: "Female", 1: "Male"}},
    "Age": {"kind": "choice", "label": "Age group", "options": AGE_OPTIONS},
    "Education": {
        "kind": "choice", "label": "Education level",
        "options": {
            1: "Never attended or kindergarten only", 2: "Grades 1 to 8",
            3: "Grades 9 to 11", 4: "High school graduate",
            5: "Some college or technical school", 6: "College graduate",
        },
    },
    "Income": {
        "kind": "choice", "label": "Annual household income (US dollars)",
        "options": {
            1: "Less than 10,000", 2: "10,000 to under 15,000",
            3: "15,000 to under 20,000", 4: "20,000 to under 25,000",
            5: "25,000 to under 35,000", 6: "35,000 to under 50,000",
            7: "50,000 to under 75,000", 8: "75,000 or more",
        },
    },
}