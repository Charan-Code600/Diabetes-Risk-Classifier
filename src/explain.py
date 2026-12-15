

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import IMPORTANCE_REPEATS, RANDOM_STATE
from src.eda import save_chart


def feature_importance(model, x_test, y_test):
    result = permutation_importance(
        model,
        x_test,
        y_test,
        scoring="roc_auc",
        n_repeats=IMPORTANCE_REPEATS,
        random_state=RANDOM_STATE,
    )
    table = pd.DataFrame(
        {
            "feature": x_test.columns,
            "auc_drop": result.importances_mean,
            "std": result.importances_std,
        }
    )
    return table.sort_values("auc_drop", ascending=False)


def plot_feature_importance(table):
    plt.figure(figsize=(8, 5))
    plt.barh(table["feature"], table["auc_drop"], xerr=table["std"])
    plt.gca().invert_yaxis()
    plt.title("Permutation importance (test set)")
    plt.xlabel("Drop in ROC-AUC when the column is shuffled")
    save_chart("07_feature_importance.png")

