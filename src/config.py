"""Shared constants for the credit-default analysis."""

from pathlib import Path

RANDOM_STATE = 42
TEST_FRACTION = 0.20
VAL_FRACTION = 0.20  # share of the full sample held out for validation

# Decision-cost assumptions used for threshold selection.
# LGD is a planning assumption for unsecured revolving credit, not an estimate from this file.
LGD = 0.60
NIM = 0.08  # net interest margin on a performing exposure over the outcome window
UNIT_COST_FN = 5.0  # relative cost of approving a client who defaults
UNIT_COST_FP = 1.0  # relative cost of declining a client who would have paid

# Scorecard scaling: 600 points at 50:1 good:bad odds, 20 points to double the odds.
SCORE_BASE = 600
SCORE_PDO = 20
SCORE_BASE_ODDS = 50.0

UCI_PAGE = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
)
HF_CSV_URL = (
    "https://huggingface.co/datasets/scikit-learn/credit-card-clients/"
    "resolve/main/UCI_Credit_Card.csv"
)
KAGGLE_DATASET = "uciml/default-of-credit-card-clients-dataset"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
LOCAL_CSV = DATA_DIR / "uci_credit_default.csv"

TARGET = "default"
ID_COL = "ID"

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

# Policy models exclude SEX. Fairness is audited on SEX after scoring.
SCORECARD_FEATURES = [
    "LIMIT_BAL",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "UTIL1",
    "PAY_RATIO1",
    "MAX_DLQ",
    "N_DELAY",
    "MEAN_BILL",
    "MEAN_PAY_AMT",
]

GBM_FEATURES = [
    "LIMIT_BAL",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    "UTIL1",
    "UTIL2",
    "PAY_RATIO1",
    "PAY_RATIO2",
    "MAX_DLQ",
    "N_DELAY",
    "MEAN_BILL",
    "MEAN_PAY_AMT",
    "BILL_TREND",
]
