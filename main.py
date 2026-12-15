


import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import (
    DISCLAIMER,
    FEATURE_SETS,
    FINAL_FEATURE_SET,
    FINAL_MODEL_NAME,
    TARGET_RECALL,
)
from src.data_loader import check_columns, load_data
from src.eda import (
    audit_data,
    plot_glucose_bmi,
    plot_missing_zeros,
    plot_target_balance,
)
from src.error_analysis import group_error_audit, plot_group_errors, show_test_errors
from src.evaluate import (
    bootstrap_intervals,
    choose_threshold,
    evaluate_on_test,
    get_oof_probabilities,
    plot_confusion_matrix,
    plot_cv_comparison,
    plot_threshold_tradeoff,
    threshold_scores,
)
from src.explain import feature_importance, plot_feature_importance
from src.predict import show_prediction
from src.preprocess import build_preprocessor, mark_missing, split_data
from src.train import (
    compare_models,
    glucose_rule_scores,
    load_model,
    nested_cv,
    save_model,
    train_final_model,
)

MENU = """
===== Diabetes Risk Classifier =====
1. Train, test and save model
2. Predict for a new patient
3. Model info
4. Model comparison and nested CV (slow)
5. Data audit, EDA and preprocessing check
6. Error analysis
7. Threshold check and simple rule comparison
8. Feature importance
0. Exit"""


def get_train_test(data):
    clean = mark_missing(data)
    return split_data(clean, FEATURE_SETS[FINAL_FEATURE_SET])


def get_final_results(data):
    x_train, x_test, y_train, y_test = get_train_test(data)
    train_probabilities = get_oof_probabilities(x_train, y_train)
    threshold = choose_threshold(y_train, train_probabilities, TARGET_RECALL)
    model = train_final_model(x_train, y_train, FINAL_MODEL_NAME)
    return {
        "model": model,
        "threshold": threshold,
        "x_train": x_train,
        "x_test": x_test,
        "y_test": y_test,
        "probabilities": evaluate_on_test(model, x_test),
    }


def train_test_and_save(data):
    results = get_final_results(data)
    x_train, x_test = results["x_train"], results["x_test"]
    y_test = results["y_test"]
    probabilities = results["probabilities"]
    threshold = results["threshold"]

    glucose = x_test["Glucose"].fillna(x_train["Glucose"].median())
    scores = threshold_scores(y_test, probabilities, threshold)
    intervals = bootstrap_intervals(y_test, probabilities, glucose, threshold)
    auc = roc_auc_score(y_test, probabilities)
    glucose_auc = roc_auc_score(y_test, glucose)

    print(f"\n--- Final test result ({len(y_test)} rows) ---")
    print(f"Diabetic people in test data: {y_test.sum()}")
    print(f"Threshold (chosen on train): {threshold:.3f}")

    for name, value in [
        ("roc_auc", auc),
        ("recall", scores["recall"]),
        ("precision", scores["precision"]),
    ]:
        low, high = intervals[name]
        print(f"{name}: {value:.3f}  (95% CI {low:.3f} to {high:.3f})")

    print(f"flagged share: {scores['flagged_share']:.3f}")
    print(f"missed: {scores['missed']}")
    print(f"false alarms: {scores['false_alarms']}")

    rule = glucose_rule_scores(x_test, y_test)
    print("\n--- Simple rule: Glucose >= 140 (test data) ---")
    for metric, value in rule.items():
        print(f"{metric}: {value:.3f}")

    low, high = intervals["auc_gain"]
    print(f"\nROC-AUC using Glucose alone: {glucose_auc:.3f}")
    print(f"Model gain over Glucose alone: {auc - glucose_auc:.3f}")
    print(f"95% CI of the gain: {low:.3f} to {high:.3f}")

    plot_confusion_matrix(y_test, probabilities, threshold)
    save_model(
        {
            "model": results["model"],
            "model_name": FINAL_MODEL_NAME,
            "features": list(x_train.columns),
            "threshold": threshold,
            "train_min": x_train.min().to_dict(),
            "train_max": x_train.max().to_dict(),
            "train_rows": len(x_train),
            "test_rows": len(y_test),
            "test_auc": auc,
            "test_recall": scores["recall"],
            "test_precision": scores["precision"],
        }
    )


def show_model_info():
    bundle = load_model()
    print("\n--- Model info ---")
    print(f"Model: {bundle['model_name']}")
    print(f"Features: {', '.join(bundle['features'])}")
    print(f"Referral threshold: {bundle['threshold']:.3f}")
    print(f"Train rows: {bundle['train_rows']}  Test rows: {bundle['test_rows']}")
    print(f"Test ROC-AUC: {bundle['test_auc']:.3f}")
    print(f"Test recall: {bundle['test_recall']:.3f}")
    print(f"Test precision: {bundle['test_precision']:.3f}")
    print("Data: Pima Indian women, age 21 and above. Not validated for others.")
    print(DISCLAIMER)


def show_model_comparison(data):
    clean = mark_missing(data)
    results_by_set = {}

    for set_name, columns in FEATURE_SETS.items():
        x_train, _, y_train, _ = split_data(clean, columns)
        results = compare_models(x_train, y_train)
        results_by_set[set_name] = results
        print(f"\n--- Cross-validation, feature set: {set_name} ---")
        print(results.to_string(index=False, float_format="{:.3f}".format))

    plot_cv_comparison(results_by_set)


def show_nested_cv(data):
    x_train, _, y_train, _ = get_train_test(data)
    print(f"\n--- Nested CV, feature set: {FINAL_FEATURE_SET} (train data) ---")
    results = nested_cv(x_train, y_train)
    print(results.to_string(index=False, float_format="{:.3f}".format))


def show_audit_and_eda(data):
    audit_data(data)
    plot_target_balance(data)
    plot_missing_zeros(data)
    plot_glucose_bmi(data)


def show_preprocessing_check(data):
    clean = mark_missing(data)
    print("\n--- Preprocessing check ---")
    print(f"NaN values after marking zeros: {clean.isna().sum().sum()}")

    for set_name, columns in FEATURE_SETS.items():
        x_train, x_test, y_train, y_test = split_data(clean, columns)
        preprocessor = build_preprocessor()
        train_ready = preprocessor.fit_transform(x_train)
        test_ready = preprocessor.transform(x_test)

        print(f"\nFeature set: {set_name}")
        print(f"Train: {x_train.shape}  Test: {x_test.shape}")
        print(f"Diabetes rate: train {y_train.mean():.3f}  test {y_test.mean():.3f}")
        print(f"After preprocessing: train {train_ready.shape}  test {test_ready.shape}")
        print(f"NaN left: {np.isnan(train_ready).sum() + np.isnan(test_ready).sum()}")


def show_error_analysis(data):
    results = get_final_results(data)
    inputs = (
        results["x_test"],
        results["y_test"],
        results["probabilities"],
        results["threshold"],
    )

    print("\n--- Who gets wrong results (test data) ---")
    errors = show_test_errors(*inputs)
    print(errors.to_string(index=False, float_format="{:.1f}".format))

    print("\n--- Errors by age and BMI group (test data) ---")
    audit = group_error_audit(*inputs)
    print(audit.to_string(index=False, float_format="{:.3f}".format))
    plot_group_errors(audit)


def show_threshold(data):
    x_train, _, y_train, _ = get_train_test(data)
    probabilities = get_oof_probabilities(x_train, y_train)
    chosen = choose_threshold(y_train, probabilities, TARGET_RECALL)

    print(f"\n--- Threshold check (train out-of-fold, {len(y_train)} rows) ---")
    for label, threshold in [("Default 0.5", 0.5), ("Chosen", chosen)]:
        scores = threshold_scores(y_train, probabilities, threshold)
        print(f"\n{label}")
        print(f"  threshold:     {scores['threshold']:.3f}")
        print(f"  recall:        {scores['recall']:.3f}")
        print(f"  precision:     {scores['precision']:.3f}")
        print(f"  flagged share: {scores['flagged_share']:.3f}")
        print(f"  missed:        {scores['missed']}")
        print(f"  false alarms:  {scores['false_alarms']}")

    print("\nSimple rule: Glucose >= 140")
    for metric, value in glucose_rule_scores(x_train, y_train).items():
        print(f"  {metric}: {value:.3f}")

    plot_threshold_tradeoff(y_train, probabilities, chosen)


def show_feature_importance(data):
    results = get_final_results(data)
    table = feature_importance(results["model"], results["x_test"], results["y_test"])
    print("\n--- Feature importance (test data) ---")
    print(table.to_string(index=False, float_format="{:.3f}".format))
    plot_feature_importance(table)


def main():
    data = load_data()
    check_columns(data)
    actions = {
        "1": lambda: train_test_and_save(data),
        "2": lambda: show_prediction(load_model()),
        "3": show_model_info,
        "4": lambda: (show_model_comparison(data), show_nested_cv(data)),
        "5": lambda: (show_audit_and_eda(data), show_preprocessing_check(data)),
        "6": lambda: show_error_analysis(data),
        "7": lambda: show_threshold(data),
        "8": lambda: show_feature_importance(data),
    }

    while True:
        print(MENU)
        choice = input("Choose an option: ").strip()
        if choice == "0":
            print("Goodbye.")
            break
        if choice not in actions:
            print("Invalid option. Enter a number from 0 to 8.")
            continue
        try:
            actions[choice]()
        except FileNotFoundError as error:
            print(error)


if __name__ == "__main__":
    main()

