import json
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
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
EDA_GROUPS = ["Contract", "InternetService", "PaymentMethod"]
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


# ----- Section 1: Load the customer table -----
# Load and validate the customer records. Check the Desktop path, then the filenames under data.
def load_data(path):
    raw = pd.read_csv(path, dtype=str)
    required = [ID, TARGET, *FEATURES]
    missing_columns = sorted(set(required) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")

    # ----- Section 2: Clean blanks, duplicates, and churn labels -----
    # Standardize blanks, drop exact duplicates, check customer IDs, map Yes to 1, keep genuine blanks, and reject invalid numbers.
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


# ----- Section 3: Encode, scale, and split -----
# Scale numeric features for KNN and logistic regression. Encode categories. Keep the churn ratio similar in train and test. Fit preprocessing inside the pipeline.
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


# ----- Section 4: Train KNN -----
# Test neighbour count, voting weights, and distance.
def fit_knn(X_train, y_train, jobs, out):
    models = {
        "KNN": (
            KNeighborsClassifier(), True,
            {"model__n_neighbors": [5, 11, 21, 31], "model__weights": ["uniform", "distance"],
             "model__p": [1, 2]},
        ),
        # ----- Section 5: Train logistic regression -----
        # Tune regularization strength and class weighting.
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=SEED), True,
            {"model__C": [0.01, 0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
        ),
        # ----- Section 6: Train random forest -----
        # Tree splits use the unscaled numeric features.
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


# ----- Section 7: Compare the models -----
# Compare all configurations on the held-out test set. Use probabilities for ranking metrics.
def compare_models(experiments, X_test, y_test, out):
    comparison = []
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6), layout="constrained")
    ax_pr.axhline(y_test.mean(), color="gray", linestyle="--", label="Test churn prevalence")
    fig_cm, axes_cm = plt.subplots(3, 2, figsize=(9, 10), layout="constrained")
    for experiment, ax_cm in zip(experiments, axes_cm.flat):
        model_name, setting, model, cv_mean, cv_std = experiment
        label = f"{model_name} ({setting})"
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
        ConfusionMatrixDisplay.from_predictions(
            y_test, predicted, labels=[0, 1], display_labels=["Stay", "Churn"],
            ax=ax_cm, colorbar=False, cmap="Blues",
        )
        ax_cm.set_title(label)
        PrecisionRecallDisplay.from_predictions(
            y_test, score, name=label, ax=ax_pr,
            linestyle="--" if setting == "Default" else "-",
        )
    ax_pr.set_title("Precision and recall on the holdout set")
    ax_pr.legend(loc="lower left", fontsize=8)
    save_plot(fig_pr, out / "test_precision_recall.png")
    save_plot(fig_cm, out / "test_confusion_matrices.png")
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(out / "model_comparison.csv", index=False)
    return comparison


# ----- Section 8: Draw the charts -----
# Save each plot. Summarize labels, missing values, and feature distributions.
def save_plot(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_eda(train, out):
    target_counts = train[TARGET].value_counts().reindex([0, 1], fill_value=0)
    target_counts.index = ["No", "Yes"]
    pd.DataFrame({
        "count": target_counts,
        "share": target_counts / len(train),
    }).rename_axis("churn").to_csv(out / "eda_churn_distribution.csv")

    missing_counts = train[FEATURES].isna().sum()
    pd.DataFrame({
        "missing_rows": missing_counts,
        "share": missing_counts / len(train),
    }).rename_axis("feature").to_csv(out / "eda_missing_values.csv")

    train[NUMERIC].describe().to_csv(out / "eda_numeric_summary.csv")
    train.groupby(TARGET)[NUMERIC].median().to_csv(out / "eda_numeric_medians_by_churn.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    target_counts.plot.bar(ax=axes[0, 0], color=["#226C75", "#CB632F"], rot=0)
    axes[0, 0].set(title="Churn distribution", xlabel="Churn", ylabel="Customers")
    for ax, column in zip(axes.flat[1:], NUMERIC):
        bins = np.histogram_bin_edges(train[column].dropna(), bins=24)
        for label, description, color in [(0, "No", "#226C75"), (1, "Yes", "#CB632F")]:
            values = train.loc[train[TARGET] == label, column].dropna()
            if not values.empty:
                ax.hist(values, bins=bins, density=True, alpha=0.55, color=color, label=description)
        ax.set(title=column, xlabel=column, ylabel="Density")
    axes[0, 1].legend(title="Churn")
    save_plot(fig, out / "eda_churn_and_numeric.png")

    fig, axes = plt.subplots(1, len(EDA_GROUPS), figsize=(15, 4), layout="constrained")
    summaries = []
    for ax, column in zip(axes, EDA_GROUPS):
        group = train[column].fillna("(Missing)")
        rates = train.groupby(group)[TARGET].agg(customers="size", churned="sum", churn_rate="mean")
        rates = rates.sort_values("churn_rate")
        summaries.append(rates.rename_axis("category").reset_index().assign(feature=column))
        rates["churn_rate"].plot.barh(ax=ax, color="#226C75")
        ax.set(title=column, xlabel="Share who churned", ylabel="", xlim=(0, 1))
    pd.concat(summaries, ignore_index=True).to_csv(out / "eda_category_churn_rates.csv", index=False)
    save_plot(fig, out / "eda_category_churn_rates.png")


# ----- Section 9: Check groups (senior, contract, internet) -----
# Evaluate the selected model across senior citizen, contract, and internet groups.
def audit_subgroups(model, X_test, y_test, out):
    columns = ["SeniorCitizen", "Contract", "InternetService"]
    audit = X_test[columns].copy()
    audit["actual"] = y_test
    audit["predicted"] = model.predict(X_test)
    rows = []
    for attribute in columns:
        for group, part in audit.groupby(audit[attribute].fillna("(Missing)")):
            tn, fp, fn, tp = confusion_matrix(
                part["actual"], part["predicted"], labels=[0, 1],
            ).ravel()
            rows.append({
                "attribute": attribute, "group": group, "customers": len(part),
                "actual_churned": tp + fn, "actual_stayed": tn + fp,
                "predicted_churned": tp + fp,
                "recall": tp / (tp + fn) if tp + fn else None,
                "false_positive_rate": fp / (fp + tn) if fp + tn else None,
                "precision": tp / (tp + fp) if tp + fp else None,
            })
    pd.DataFrame(rows).to_csv(out / "subgroup_audit.csv", index=False)


if __name__ == "__main__":
    data, audit = load_data(DEFAULT_DATA)
    train, test = split_train_test(data)
    out = Path(__file__).resolve().parent.parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    make_eda(train, out)
    experiments = fit_knn(train[FEATURES], train[TARGET], jobs=1, out=out)
    comparison = compare_models(experiments, test[FEATURES], test[TARGET], out)
    tuned = [row for row in experiments if row[1] == "Tuned"]
    selected_name, _, selected_model, _, _ = max(tuned, key=lambda row: row[3])
    audit_subgroups(selected_model, test[FEATURES], test[TARGET], out)
    print("rows:", audit["rows_after_deduplication"])
    print("train rows:", len(train))
    print("test rows:", len(test))
    print("using:", DEFAULT_DATA)
    columns = ["model", "setting", "cv_average_precision_mean", "test_average_precision", "test_f1"]
    print(comparison[columns].round(3).to_string(index=False))
    print("subgroup audit for:", selected_name)
    subgroup = pd.read_csv(out / "subgroup_audit.csv")
    print(subgroup[["attribute", "group", "customers", "recall"]].round(3).to_string(index=False))
