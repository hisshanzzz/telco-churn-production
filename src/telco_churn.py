from pathlib import Path

import pandas as pd

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_DATA = next(
    (
        _DATA_DIR / name
        for name in ("telco_churn.csv", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
        if (_DATA_DIR / name).is_file()
    ),
    _DATA_DIR / "telco_churn.csv",
)


def load_data(path):
    raw = pd.read_csv(path, dtype=str)
    return raw
