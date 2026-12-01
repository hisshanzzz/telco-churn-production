from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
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
    # Load the CSV.
    raw = pd.read_csv(path, dtype=str)
    required = [ID, TARGET, *FEATURES]
    missing_columns = sorted(set(required) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")

    # Clean the dataset.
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


# Prepare the features (encode, scale, split).
def build_preprocess(scale_numeric=True):
    # The three numeric columns are on different scales, so bring them together.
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


if __name__ == "__main__":
    data, audit = load_data(DEFAULT_DATA)
    train, test = split_train_test(data)
    preprocess = build_preprocess(scale_numeric=True)
    preprocess.fit(train[FEATURES])
    print("rows:", audit["rows_after_deduplication"])
    print("blank TotalCharges:", int(data["TotalCharges"].isna().sum()))
    print("customerID in features:", ID in FEATURES)
    print("train rows:", len(train))
    print("test rows:", len(test))
    print("using:", DEFAULT_DATA)
