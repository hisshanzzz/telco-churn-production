# Telco Customer Churn

**Student:** Mohamed Jaufer Mohamed Hisshan  
**Module:** CM2604 Machine Learning  
**Repository:** https://github.com/hisshanzzz/telco-churn-production

This project predicts whether a telecom customer will leave the company (churn). It uses the IBM Telco Customer Churn dataset, explores the table, then trains and compares three binary classifiers: K-Nearest Neighbours, Logistic Regression, and Random Forest. Models are tuned with stratified cross-validation and compared on held-out test metrics that suit an imbalanced churn label (average precision, F1, recall, ROC-AUC). Charts and a short subgroup audit are written under `outputs/`.

## Dataset

Download the IBM Telco Customer Churn dataset from Kaggle (free account required):

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Kaggle saves the file as `WA_Fn-UseC_-Telco-Customer-Churn.csv`. Place it in a `data/` folder at the project root. You may rename it to `telco_churn.csv`. The script looks for these paths in order:

1. `C:\Users\USER\Desktop\ML coursework\dataset\telco_churn.csv` (local Desktop copy used during development)
2. `data/telco_churn.csv`
3. `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

The CSV is not stored in Git. `.gitignore` excludes `data/`. Cite the Kaggle link in the report so a marker can download the same file.

## Setup (Windows, VS Code)

Use Python 3.11 or 3.12. Python 3.14 is not used here because the pinned pandas build did not install cleanly on that version.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If `python` is not recognised, try `py -3.12 -m venv .venv` instead.

In VS Code, press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, and pick `.venv\Scripts\python.exe`.

## Run the pipeline

From the project root, with the virtual environment active:

```powershell
.\.venv\Scripts\python.exe src\telco_churn.py
```

The script loads and cleans the table, splits train/test (80/20, stratified, seed 42), runs EDA plots, fits baseline and tuned KNN / Logistic Regression / Random Forest, prints a comparison table, saves charts under `outputs/`, and writes `outputs/subgroup_audit.csv` for the selected tuned model.

## Project layout

```text
telco-churn-production/
├── data/                 # CSV goes here; ignored by Git
├── outputs/              # charts and audit CSV; ignored by Git
├── src/
│   └── telco_churn.py    # full pipeline
├── .gitignore
├── requirements.txt
└── README.md
```

## Dependencies

Pinned in `requirements.txt`:

- pandas 2.2.3
- numpy 2.3.5
- matplotlib 3.10.8
- scikit-learn 1.8.0