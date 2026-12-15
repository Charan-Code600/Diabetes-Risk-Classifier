

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.config import AGE_BINS, AGE_LABELS, BMI_BINS, BMI_LABELS
from src.eda import save_chart


def show_test_errors(x_test, y_test, probabilities, threshold):
    flagged = probabilities >= threshold
    groups = {
        "Caught diabetics": (y_test == 1) & flagged,
        "Missed diabetics": (y_test == 1) & ~flagged,
        "False alarms": (y_test == 0) & flagged,
        "Correct healthy": (y_test == 0) & ~flagged,
    }
    rows = []
    for name, mask in groups.items():
        row = {"group": name, "rows": int(mask.sum())}
        for column in ["Glucose", "BMI", "Age"]:
            row[f"median_{column}"] = x_test.loc[mask, column].median()
        rows.append(row)
    return pd.DataFrame(rows)


def group_error_audit(x_test, y_test, probabilities, threshold):
    flagged = pd.Series(probabilities >= threshold, index=y_test.index)
    age_groups = pd.cut(x_test["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    bmi_groups = pd.cut(x_test["BMI"], bins=BMI_BINS, labels=BMI_LABELS, right=False)

    rows = []
    for feature, groups, labels in [
        ("Age", age_groups, AGE_LABELS),
        ("BMI", bmi_groups, BMI_LABELS),
    ]:
        for label in labels:
            in_group = groups == label
            diabetic = in_group & (y_test == 1)
            healthy = in_group & (y_test == 0)
            rows.append(
                {
                    "feature": feature,
                    "group": label,
                    "rows": int(in_group.sum()),
                    "diabetics": int(diabetic.sum()),
                    "missed": int((diabetic & ~flagged).sum()),
                    "false_alarms": int((healthy & flagged).sum()),
                    "missed_rate": (~flagged[diabetic]).mean(),
                    "false_alarm_rate": flagged[healthy].mean(),
                }
            )
    return pd.DataFrame(rows)


def plot_group_errors(audit):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, feature in zip(axes, ["Age", "BMI"]):
        part = audit[audit["feature"] == feature].set_index("group")
        part[["missed_rate", "false_alarm_rate"]].plot(kind="bar", ax=ax, rot=0)
        ax.set_title(f"Error rates by {feature} group (test set)")
        ax.set_xlabel(f"{feature} group")
        ax.set_ylabel("Rate")
    save_chart("08_group_errors.png")

