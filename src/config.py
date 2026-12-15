

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

DATA_FILE = DATA_DIR / "diabetes.csv"

TARGET_COLUMN = "Outcome"
RANDOM_STATE = 42
TEST_SIZE = 0.2

EXPECTED_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]


ZERO_AS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


FEATURE_SETS = {
    "All": [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
    ],
    "Reduced": [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
    ],
}


CV_SPLITS = 5
CV_REPEATS = 5
GLUCOSE_RULE_CUT = 140


FINAL_FEATURE_SET = "Reduced"
NESTED_REPEATS = 2


FINAL_MODEL_NAME = "Logistic Regression"
TARGET_RECALL = 0.80


BOOTSTRAP_ROUNDS = 2000


AGE_BINS = [20, 30, 45, 120]
AGE_LABELS = ["21-30", "31-45", "46+"]
BMI_BINS = [0, 30, 40, 100]
BMI_LABELS = ["under 30", "30-39.9", "40+"]
IMPORTANCE_REPEATS = 30


MODEL_FILE = MODELS_DIR / "diabetes_model.joblib"
INPUT_RANGES = {
    "Pregnancies": (0, 20),
    "Glucose": (40, 300),
    "BloodPressure": (30, 140),
    "BMI": (10, 70),
    "DiabetesPedigreeFunction": (0.05, 2.5),
    "Age": (21, 90),
}
OPTIONAL_INPUTS = ["BloodPressure", "BMI"]
WHOLE_NUMBER_INPUTS = ["Pregnancies", "Age"]
DISCLAIMER = "This is a screening aid, not a diagnosis. Please consult a doctor."

