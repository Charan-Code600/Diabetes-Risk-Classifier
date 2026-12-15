

# Diabetes Risk Classifier

A command-line screening tool that estimates, from six measurements, whether a person should be sent for further diabetes testing.

> **This is a learning and portfolio project. It is not a medical device and it does not diagnose diabetes.** It was trained on a small, old dataset of one specific population and has not been validated on anyone else.

## The problem

A clinic cannot give every patient a full check-up at once and wants a list of who to test first. The two possible mistakes do not cost the same:

- **Missed case** (a diabetic person is not referred): the costly mistake.
- **False alarm** (a healthy person is referred): one extra test.

So the referral threshold was chosen to catch most diabetic people, accepting more false alarms.

## Results on the test set

154 people who were not used for training or for any decision (54 of them diabetic).

| Metric | Value | 95% confidence interval |
|---|---|---|
| ROC-AUC | 0.816 | 0.743 to 0.875 |
| Recall | 0.815 (44 of 54 found, 10 missed) | 0.709 to 0.915 |
| Precision | 0.579 (44 of 76 referred were diabetic) | 0.468 to 0.686 |

- 49% of all people are referred. 32 of 100 non-diabetic people get a false alarm.
- The simple rule "refer if Glucose >= 140" found only 46% of diabetic people, with precision 0.610.
- ROC-AUC with Glucose alone is 0.765. The model adds 0.051 (95% interval 0.008 to 0.099), so the real gain may be small.

## Data

[Pima Indians Diabetes Database](https://www.kaggle.com/datasets/mragpavank/diabetes), the copy uploaded to Kaggle by PAVAN KUMAR D (`diabetes.csv`, 768 rows, 9 columns). It is not the original upload and its page lists the license as **Unknown**, so the file is not included in this repository.

All patients are women of Pima Native American heritage, at least 21 years old ([description](https://search.r-project.org/CRAN/refmans/VIM/html/diabetes.html)).

268 of 768 people (34.9%) are diabetic.

![Target balance](reports/01_target_balance.png)

### Hidden missing values

The file contains no `NaN`, but in five columns a value of 0 really means "not measured". 376 of 768 rows have at least one.

| Column | Zeros | Share |
|---|---|---|
| Glucose | 5 | 0.7% |
| BloodPressure | 35 | 4.6% |
| SkinThickness | 227 | 29.6% |
| Insulin | 374 | 48.7% |
| BMI | 11 | 1.4% |

Deleting those rows would remove about half the data. The zeros are turned into `NaN`, filled with the training median, and a "was missing" indicator column is added.

![Hidden missing values](reports/02_missing_zeros.png)

### Glucose and BMI

Diabetic people tend to have higher Glucose and BMI, but the groups overlap a lot.

![Glucose and BMI by outcome](reports/03_glucose_bmi_by_outcome.png)

## Method

1. Stratified split: 614 rows for training, 154 for testing.
2. All preprocessing (median imputation, indicators, scaling) is inside a scikit-learn `Pipeline`, fitted on training rows only.
3. The decision rules below were written down before looking at any result.

| Decision | Rule fixed in advance | Outcome |
|---|---|---|
| Features | Use the smaller set if its best CV AUC is within 0.01 of the best | 6 features (Insulin and SkinThickness dropped) |
| Model | Keep Logistic Regression unless another model is at least 0.02 better | Logistic Regression |
| Tuning | Use tuned settings only if better in 8 of 10 nested folds and one setting is chosen 8 times | Default settings |
| Test set | Evaluate after everything is fixed | Done |

The target recall of 0.80 is a project assumption, not a medical standard.

### Model comparison

Repeated stratified cross-validation (5 folds, 5 repeats) on the training data, 6 features:

| Model | ROC-AUC (std) | Recall | Precision |
|---|---|---|---|
| Logistic Regression | 0.840 (0.038) | 0.593 | 0.748 |
| SVC | 0.835 (0.031) | 0.565 | 0.725 |
| Random Forest | 0.827 (0.033) | 0.582 | 0.698 |
| Gradient Boosting | 0.822 (0.031) | 0.584 | 0.660 |
| KNN | 0.798 (0.039) | 0.569 | 0.673 |
| Dummy baseline | 0.500 (0.000) | 0.000 | 0.000 |

The differences between the top models are small compared with their spread. Logistic Regression is not a clear winner; it is kept because it is the simplest to explain.

![Cross-validation comparison](reports/04_cv_comparison.png)

Nested cross-validation showed tuning gains of 0.005 to 0.009 AUC, which were not stable enough to pass the rule.

### Threshold

The threshold is the highest one with recall of at least 0.80 on out-of-fold training predictions.

| Threshold | Recall | Precision | Referred | Missed (of 214) | False alarms |
|---|---|---|---|---|---|
| 0.500 | 0.598 | 0.744 | 28.0% | 86 | 44 |
| 0.278 (chosen) | 0.804 | 0.581 | 48.2% | 42 | 124 |

![Recall and precision by threshold](reports/05_threshold_tradeoff.png)

### Test set confusion matrix

![Confusion matrix](reports/06_confusion_matrix.png)

### What the model relies on

Permutation importance on the test set: how much ROC-AUC drops when one column is shuffled. Glucose matters far more than anything else (0.154), then BMI (0.033) and Pregnancies (0.031). This shows what the model uses, not what causes diabetes.

![Feature importance](reports/07_feature_importance.png)

### Where the model is weaker

| Group (test set) | Diabetic people | Missed | False alarm rate |
|---|---|---|---|
| Age 21-30 | 18 | 7 | 24% |
| Age 31-45 | 26 | 3 | 43% |
| Age 46+ | 10 | 0 | 60% |
| BMI under 30 | 10 | 5 | 12% |
| BMI 30-39.9 | 33 | 5 | 43% |
| BMI 40+ | 11 | 0 | 83% |

Younger and leaner diabetic people are missed more often; older and heavier healthy people are referred more often. The groups are very small, so treat this as a warning sign, not a firm finding.

![Errors by age and BMI group](reports/08_group_errors.png)

## Limitations

- Only Pima women aged 21 and above. It should not be used for Indian patients, men, children or any other group without new validation.
- The data is old and small. The test intervals are wide, and 80% recall is not guaranteed.
- Glucose must be the 2-hour value from an oral glucose tolerance test (OGTT). That test is itself used to diagnose diabetes, which limits the tool's value as a first screening step.
- `DiabetesPedigreeFunction` is a family history score that a patient will not normally know.
- About half of all people are referred, which may be more than a clinic can test.
- A probability below the threshold does not rule out diabetes.

## How to run

Tested with Python 3.13.1 on Windows.

```powershell
git clone https://github.com/Charan-Code600/Diabetes-Risk-Classifier.git
cd Diabetes-Risk-Classifier
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
mkdir data
```

Download `diabetes.csv` from the Kaggle page above into the `data` folder, then:

```powershell
python main.py
```

Choose option **1** first: it trains, tests and saves the model.

| Option | Action |
|---|---|
| 1 | Train, test and save the model |
| 2 | Predict for a new patient |
| 3 | Show model info |
| 4 | Model comparison and nested CV (slow) |
| 5 | Data audit, charts and preprocessing check |
| 6 | Error analysis |
| 7 | Threshold check and simple rule comparison |
| 8 | Feature importance |
| 0 | Exit |

## Where each number comes from

| Numbers in this README | Menu option |
|---|---|
| Test results, confusion matrix | 1 |
| Model comparison, tuning gains | 4 |
| Class balance, missing values, first three charts | 5 |
| Group errors | 6 |
| Threshold table | 7 |
| Feature importance | 8 |

## Project structure

```
main.py              menu
src/
  config.py          paths and settings
  data_loader.py     read the CSV and check columns
  eda.py             data audit and first charts
  preprocess.py      hidden missing values, split, pipeline
  train.py           models, cross-validation, save and load
  evaluate.py        threshold, test evaluation, charts
  error_analysis.py  where the model is wrong
  explain.py         feature importance
  predict.py         input checks and prediction
reports/             charts
```

## License

The code is under the [MIT License](LICENSE). The license does not cover the dataset.