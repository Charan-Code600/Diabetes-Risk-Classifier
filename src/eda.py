

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import REPORTS_DIR, TARGET_COLUMN, ZERO_AS_MISSING


def audit_data(data):
    print("\n--- Data types ---")
    print(data.dtypes)
    print(f"\nNaN values in whole table: {data.isna().sum().sum()}")
    print(f"Duplicate rows: {data.duplicated().sum()}")

    print("\n--- Hidden missing values (zeros) ---")
    for column in ZERO_AS_MISSING:
        count = (data[column] == 0).sum()
        percent = count / len(data) * 100
        print(f"{column:<15} {count:>4}  ({percent:.1f}%)")
    any_zero = (data[ZERO_AS_MISSING] == 0).any(axis=1).sum()
    print(f"Rows with at least one hidden missing value: {any_zero}")

    print("\n--- Diabetes rate: value missing vs present ---")
    for column in ZERO_AS_MISSING:
        is_missing = data[column] == 0
        rate_missing = data.loc[is_missing, TARGET_COLUMN].mean()
        rate_present = data.loc[~is_missing, TARGET_COLUMN].mean()
        print(f"{column:<15} missing {rate_missing:.3f}  present {rate_present:.3f}")


def save_chart(filename):
    REPORTS_DIR.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / filename, dpi=150)
    plt.close()
    print(f"Saved: reports/{filename}")


def plot_target_balance(data):
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=data, x=TARGET_COLUMN)
    ax.bar_label(ax.containers[0])
    plt.title("Target balance (0 = no diabetes, 1 = diabetes)")
    save_chart("01_target_balance.png")


def plot_missing_zeros(data):
    counts = (data[ZERO_AS_MISSING] == 0).sum()
    plt.figure(figsize=(8, 4))
    ax = sns.barplot(x=counts.index, y=counts.values)
    ax.bar_label(ax.containers[0])
    plt.title("Hidden missing values (zeros) per column")
    plt.xlabel("Column")
    plt.ylabel("Number of rows")
    save_chart("02_missing_zeros.png")


def plot_glucose_bmi(data):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, column in zip(axes, ["Glucose", "BMI"]):
        values = data[column].replace(0, np.nan)
        sns.boxplot(x=data[TARGET_COLUMN], y=values, ax=ax)
        ax.set_title(f"{column} by outcome")
    save_chart("03_glucose_bmi_by_outcome.png")

