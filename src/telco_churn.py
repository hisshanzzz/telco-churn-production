import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
ID = "customerID"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL
SEED = 42
TEST_SIZE = 0.20
FOLDS = 5
_DESKTOP_DATA = Path(r"c:\Users\USER\Desktop\ML coursework\dataset\telco_churn.csv")
_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_DATA = next(
    (
        candidate
        for candidate in (
            _DESKTOP_DATA,
            _DATA_DIR / "telco_churn.csv",
            _DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        )
        if candidate.is_file()
    ),
    _DESKTOP_DATA,
)


def load_data(path):
    # Load the customer table from the CSV.
    raw = pd.read_csv(path, dtype=str)
    required = [ID, TARGET, *FEATURES]
    missing_columns = sorted(set(required) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")

    # Clean blanks, duplicates, and the churn labels.
    data = raw[required].apply(lambda column: column.str.strip().replace("", np.nan))
    duplicate_count = int(data.duplicated().sum())
    data = data.drop_duplicates().reset_index(drop=True)
    if data[ID].isna().any() or data[ID].duplicated().any():
        raise ValueError("A customer ID is missing or appears on conflicting rows.")

    data[TARGET] = data[TARGET].str.lower().map({"no": 0, "yes": 1})
    if data[TARGET].isna().any() or data[TARGET].nunique() != 2:
        raise ValueError("Churn must contain both Yes and No and no missing labels.")
    data[TARGET] = data[TARGET].astype(int)

    for column in NUMERIC:
        values = data[column].copy()
        data[column] = pd.to_numeric(values, errors="coerce")
        invalid = values.notna() & (
            data[column].isna() | ~np.isfinite(data[column]) | (data[column] < 0)
        )
        if invalid.any():
            raise ValueError(f"{column} contains {int(invalid.sum())} invalid values.")

    audit = {
        "input_file": path.name,
        "input_sha256": sha256(path.read_bytes()).hexdigest(),
        "input_rows": int(len(raw)),
        "input_columns": int(raw.shape[1]),
        "rows_after_deduplication": int(len(data)),
        "exact_duplicates_removed": duplicate_count,
        "extra_columns_ignored": sorted(set(raw.columns) - set(required)),
        "feature_columns": FEATURES,
    }
    return data, audit


# Encode categories, scale the numbers, and split train and test.
def build_preprocess(scale_numeric=True):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="(Missing)")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC),
        ("categorical", Pipeline(categorical_steps), CATEGORICAL),
    ])


def split_train_test(data):
    train, test = train_test_split(
        data, test_size=TEST_SIZE, random_state=SEED, stratify=data[TARGET],
    )
    return train, test


def build_pipeline(estimator, scale_numeric):
    return Pipeline([
        ("preprocess", build_preprocess(scale_numeric)),
        ("model", estimator),
    ])


# Train KNN on the prepared customers.
def fit_knn(X_train, y_train, jobs, out):
    models = {
        "KNN": (
            KNeighborsClassifier(), True,
            {"model__n_neighbors": [5, 11, 21, 31], "model__weights": ["uniform", "distance"],
             "model__p": [1, 2]},
        ),
        # Train logistic regression on the same prepared customers.
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=SEED), True,
            {"model__C": [0.01, 0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
        ),
        # Train random forest on the same prepared customers.
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=1), False,
            {"model__n_estimators": [100, 200], "model__max_depth": [None, 12],
             "model__min_samples_leaf": [1, 5]},
        ),
    }
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    experiments = []
    for model_name, (estimator, scale, grid) in models.items():
        print(f"Training {model_name} (default and tuned)", flush=True)
        pipeline = build_pipeline(estimator, scale)
        scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="average_precision",
            n_jobs=jobs, error_score="raise",
        )
        pipeline.fit(X_train, y_train)
        experiments.append((model_name, "Default", pipeline, scores.mean(), scores.std()))

        search = GridSearchCV(
            pipeline, grid, cv=cv, scoring="average_precision",
            n_jobs=jobs, error_score="raise",
        )
        search.fit(X_train, y_train)
        trials = pd.DataFrame(search.cv_results_)
        trials.sort_values("rank_test_score").to_csv(
            out / f"grid_{model_name.lower().replace(' ', '_')}.csv", index=False,
        )
        best_std = trials.loc[search.best_index_, "std_test_score"]
        experiments.append((model_name, "Tuned", search.best_estimator_, search.best_score_, best_std))
    return experiments


# Compare KNN, logistic regression, and random forest.
def compare_models(experiments, X_test, y_test, out):
    comparison = []
    for model_name, setting, model, cv_mean, cv_std in experiments:
        score = model.predict_proba(X_test)[:, 1]
        predicted = model.predict(X_test)
        tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
        comparison.append({
            "model": model_name, "setting": setting,
            "cv_average_precision_mean": cv_mean, "cv_average_precision_std": cv_std,
            "test_average_precision": average_precision_score(y_test, score),
            "test_roc_auc": roc_auc_score(y_test, score),
            "test_f1": f1_score(y_test, predicted, zero_division=0),
            "test_recall": recall_score(y_test, predicted, zero_division=0),
            "test_precision": precision_score(y_test, predicted, zero_division=0),
            "test_accuracy": accuracy_score(y_test, predicted),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "model_parameters": json.dumps(model.named_steps["model"].get_params(), sort_keys=True),
        })
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(out / "model_comparison.csv", index=False)
    return comparison


if __name__ == "__main__":
    data, audit = load_data(DEFAULT_DATA)
    train, test = split_train_test(data)
    out = Path(__file__).resolve().parent.parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    experiments = fit_knn(train[FEATURES], train[TARGET], jobs=1, out=out)
    comparison = compare_models(experiments, test[FEATURES], test[TARGET], out)
    print("rows:", audit["rows_after_deduplication"])
    print("train rows:", len(train))
    print("test rows:", len(test))
    print("using:", DEFAULT_DATA)
    columns = ["model", "setting", "cv_average_precision_mean", "test_average_precision", "test_f1"]
    print(comparison[columns].round(3).to_string(index=False))
