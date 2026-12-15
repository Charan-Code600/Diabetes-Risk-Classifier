
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import (
    CV_REPEATS,
    CV_SPLITS,
    GLUCOSE_RULE_CUT,
    NESTED_REPEATS,
    RANDOM_STATE,
)
from src.config import MODEL_FILE, MODELS_DIR
from src.preprocess import build_preprocessor


def get_models():
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(),
        "SVC": SVC(),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def build_pipeline(model):
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )


def get_scoring():
    return {
        "roc_auc": "roc_auc",
        "recall": "recall",
        "precision": make_scorer(precision_score, zero_division=0),
        "accuracy": "accuracy",
    }


def glucose_rule_scores(x_train, y_train):
    flagged = (x_train["Glucose"] >= GLUCOSE_RULE_CUT).astype(int)
    return {
        "recall": recall_score(y_train, flagged),
        "precision": precision_score(y_train, flagged),
        "accuracy": accuracy_score(y_train, flagged),
    }


def compare_models(x_train, y_train):
    cv = RepeatedStratifiedKFold(
        n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE
    )
    rows = []
    for name, model in get_models().items():
        scores = cross_validate(
            build_pipeline(model),
            x_train,
            y_train,
            cv=cv,
            scoring=get_scoring(),
            n_jobs=-1,
        )
        rows.append(
            {
                "model": name,
                "auc": scores["test_roc_auc"].mean(),
                "auc_std": scores["test_roc_auc"].std(),
                "recall": scores["test_recall"].mean(),
                "precision": scores["test_precision"].mean(),
                "accuracy": scores["test_accuracy"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("auc", ascending=False)


def get_param_grids():
    return {
        "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10, 100]},
        "SVC": {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]},
        "Random Forest": {
            "model__max_depth": [3, 5, None],
            "model__min_samples_leaf": [1, 5, 10],
        },
        "Gradient Boosting": {
            "model__n_estimators": [50, 100],
            "model__learning_rate": [0.03, 0.1],
            "model__max_depth": [2, 3],
        },
    }


def nested_cv(x_train, y_train):
    outer_cv = RepeatedStratifiedKFold(
        n_splits=CV_SPLITS, n_repeats=NESTED_REPEATS, random_state=RANDOM_STATE
    )
    inner_cv = StratifiedKFold(
        n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    models = get_models()
    rows = []
    for name, grid in get_param_grids().items():
        default = cross_validate(
            build_pipeline(models[name]),
            x_train,
            y_train,
            cv=outer_cv,
            scoring="roc_auc",
            n_jobs=-1,
        )["test_score"]
        search = GridSearchCV(
            build_pipeline(models[name]), grid, cv=inner_cv, scoring="roc_auc"
        )
        tuned = cross_validate(
            search,
            x_train,
            y_train,
            cv=outer_cv,
            scoring="roc_auc",
            return_estimator=True,
            n_jobs=-1,
        )
        difference = tuned["test_score"] - default
        chosen = [str(estimator.best_params_) for estimator in tuned["estimator"]]
        rows.append(
            {
                "model": name,
                "default_auc": default.mean(),
                "tuned_auc": tuned["test_score"].mean(),
                "better": (difference > 1e-9).sum(),
                "same": (abs(difference) <= 1e-9).sum(),
                "worse": (difference < -1e-9).sum(),
                "top_setting_count": max(chosen.count(item) for item in chosen),
            }
        )
    return pd.DataFrame(rows)



def train_final_model(x_train, y_train, model_name):
    pipeline = build_pipeline(get_models()[model_name])
    pipeline.fit(x_train, y_train)
    return pipeline



def save_model(bundle):
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_FILE)
    print(f"Model saved: models/{MODEL_FILE.name}")


def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError("Model not found. Run menu option 1 first.")
    return joblib.load(MODEL_FILE)

