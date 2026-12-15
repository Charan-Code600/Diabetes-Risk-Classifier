


import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import (
    BOOTSTRAP_ROUNDS,
    CV_SPLITS,
    FINAL_MODEL_NAME,
    RANDOM_STATE,
)
from src.eda import save_chart
from src.train import build_pipeline, get_models


def plot_cv_comparison(results_by_set):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for ax, (set_name, results) in zip(axes, results_by_set.items()):
        ax.errorbar(results["auc"], results["model"], xerr=results["auc_std"], fmt="o")
        ax.set_title(f"Feature set: {set_name}")
        ax.set_xlabel("ROC-AUC (mean and std)")
        ax.invert_yaxis()
    save_chart("04_cv_comparison.png")


def get_oof_probabilities(x_train, y_train):
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    pipeline = build_pipeline(get_models()[FINAL_MODEL_NAME])
    probabilities = cross_val_predict(
        pipeline, x_train, y_train, cv=cv, method="predict_proba"
    )
    return probabilities[:, 1]


def choose_threshold(y_true, probabilities, target_recall):
    _, recall, thresholds = precision_recall_curve(y_true, probabilities)
    return thresholds[recall[:-1] >= target_recall].max()


def threshold_scores(y_true, probabilities, threshold):
    flagged = (probabilities >= threshold).astype(int)
    return {
        "threshold": threshold,
        "recall": recall_score(y_true, flagged),
        "precision": precision_score(y_true, flagged),
        "flagged_share": flagged.mean(),
        "missed": int(((y_true == 1) & (flagged == 0)).sum()),
        "false_alarms": int(((y_true == 0) & (flagged == 1)).sum()),
    }


def plot_threshold_tradeoff(y_true, probabilities, chosen_threshold):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, recall[:-1], label="Recall")
    plt.plot(thresholds, precision[:-1], label="Precision")
    plt.axvline(
        chosen_threshold,
        color="black",
        linestyle="--",
        label=f"Chosen threshold: {chosen_threshold:.3f}",
    )
    plt.axvline(0.5, color="gray", linestyle=":", label="Default 0.5")
    plt.title("Recall and precision by threshold (train, out-of-fold)")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.legend()
    save_chart("05_threshold_tradeoff.png")


def evaluate_on_test(model, x_test):
    return model.predict_proba(x_test)[:, 1]


def bootstrap_intervals(y_true, probabilities, glucose, threshold):
    rng = np.random.default_rng(RANDOM_STATE)
    y_true = np.asarray(y_true)
    glucose = np.asarray(glucose)
    samples = {"roc_auc": [], "recall": [], "precision": [], "auc_gain": []}

    for _ in range(BOOTSTRAP_ROUNDS):
        rows = rng.integers(0, len(y_true), len(y_true))
        scores = threshold_scores(y_true[rows], probabilities[rows], threshold)
        model_auc = roc_auc_score(y_true[rows], probabilities[rows])
        glucose_auc = roc_auc_score(y_true[rows], glucose[rows])
        samples["roc_auc"].append(model_auc)
        samples["recall"].append(scores["recall"])
        samples["precision"].append(scores["precision"])
        samples["auc_gain"].append(model_auc - glucose_auc)

    return {
        name: np.percentile(values, [2.5, 97.5]) for name, values in samples.items()
    }


def plot_confusion_matrix(y_true, probabilities, threshold):
    flagged = (probabilities >= threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        flagged,
        display_labels=["No diabetes", "Diabetes"],
        cmap="Blues",
        colorbar=False,
    )
    plt.title(f"Test set confusion matrix (threshold {threshold:.3f})")
    save_chart("06_confusion_matrix.png")

