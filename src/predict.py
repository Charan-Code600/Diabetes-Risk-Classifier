

import numpy as np
import pandas as pd

from src.config import (
    DISCLAIMER,
    INPUT_RANGES,
    OPTIONAL_INPUTS,
    WHOLE_NUMBER_INPUTS,
)


def ask_number(name):
    low, high = INPUT_RANGES[name]
    optional = name in OPTIONAL_INPUTS
    hint = ", press Enter if unknown" if optional else ""

    while True:
        text = input(f"{name} ({low} to {high}{hint}): ").strip()
        if text == "" and optional:
            return np.nan
        try:
            value = float(text)
        except ValueError:
            print("Please enter a number.")
            continue
        if not low <= value <= high:
            print(f"Value must be between {low} and {high}.")
        elif name in WHOLE_NUMBER_INPUTS and not value.is_integer():
            print("Please enter a whole number.")
        else:
            return value


def ask_patient(features):
    print("\nEnter patient details.")
    print("Glucose means the 2-hour OGTT plasma glucose in mg/dL.")
    return {name: ask_number(name) for name in features}


def predict_patient(bundle, values):
    patient = pd.DataFrame([values], columns=bundle["features"])
    probability = bundle["model"].predict_proba(patient)[0, 1]

    unusual = []
    for name in bundle["features"]:
        value = values[name]
        if value < bundle["train_min"][name] or value > bundle["train_max"][name]:
            unusual.append(name)

    return probability, probability >= bundle["threshold"], unusual


def show_prediction(bundle):
    values = ask_patient(bundle["features"])
    probability, refer, unusual = predict_patient(bundle, values)

    print(f"\nEstimated probability of diabetes: {probability:.1%}")
    print(f"Referral threshold: {bundle['threshold']:.1%}")
    if refer:
        print("Result: REFER for further testing")
    else:
        print("Result: Below referral threshold (this does not rule out diabetes)")
    if unusual:
        print(f"Warning: outside the training data range: {', '.join(unusual)}")
    print(DISCLAIMER)

