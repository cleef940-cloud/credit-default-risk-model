"""Load, clean, and split the UCI credit-card default data."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    HF_CSV_URL,
    KAGGLE_DATASET,
    LOCAL_CSV,
    PAY_COLS,
    RANDOM_STATE,
    TARGET,
    TEST_FRACTION,
    UCI_ZIP_URL,
    VAL_FRACTION,
)

KAGGLE_CSV_CANDIDATES = [
    Path("/kaggle/input/default-of-credit-card-clients-dataset/UCI_Credit_Card.csv"),
    Path("/kaggle/input") / KAGGLE_DATASET / "UCI_Credit_Card.csv",
]


def _read_url(url: str, timeout: int = 90) -> bytes:
    req = Request(url, headers={"User-Agent": "credit-default-risk-model/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "default payment next month": TARGET,
        "default.payment.next.month": TARGET,
        "PAY_1": "PAY_0",
    }
    out = df.rename(columns=rename).copy()
    if "ID" not in out.columns:
        out.insert(0, "ID", range(1, len(out) + 1))
    if TARGET not in out.columns:
        raise ValueError(f"Target column missing. Columns: {list(out.columns)}")
    return out


def load_raw_frame(local_csv: Path | None = None) -> pd.DataFrame:
    """Load the dataset from Kaggle input, a local CSV, UCI, or a CSV mirror."""
    for path in KAGGLE_CSV_CANDIDATES:
        if path.exists():
            return standardize_columns(pd.read_csv(path))

    csv_path = Path(local_csv) if local_csv is not None else LOCAL_CSV
    if csv_path.exists():
        return standardize_columns(pd.read_csv(csv_path))

    # Relative paths when the notebook is executed from notebooks/
    for rel in [Path("data/uci_credit_default.csv"), Path("../data/uci_credit_default.csv")]:
        if rel.exists():
            return standardize_columns(pd.read_csv(rel))

    try:
        raw = _read_url(UCI_ZIP_URL)
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            xls_names = [n for n in zf.namelist() if n.lower().endswith(".xls")]
            if not xls_names:
                raise FileNotFoundError("UCI zip had no .xls file")
            with zf.open(xls_names[0]) as fh:
                df = pd.read_excel(fh, header=1)
        return standardize_columns(df)
    except Exception:
        raw = _read_url(HF_CSV_URL)
        return standardize_columns(pd.read_csv(io.BytesIO(raw)))


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Recode undocumented category codes and keep repayment codes intact.

    EDUCATION values 0, 5, and 6 are undocumented in the UCI codebook and are
    grouped with 4 ('others'). MARRIAGE value 0 is grouped with 3 ('others').
    PAY_* values -2 and 0 are retained: they are common in this file even though
    the short UCI note lists only -1 and positive delays.
    """
    out = df.copy()
    out["EDUCATION"] = out["EDUCATION"].replace({0: 4, 5: 4, 6: 4}).astype(int)
    out["MARRIAGE"] = out["MARRIAGE"].replace({0: 3}).astype(int)
    out["SEX"] = out["SEX"].astype(int)
    out[TARGET] = out[TARGET].astype(int)
    for col in PAY_COLS:
        out[col] = out[col].astype(int)
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add utilization, payment-ratio, and delinquency summaries."""
    out = df.copy()
    limit = out["LIMIT_BAL"].clip(lower=1)
    out["UTIL1"] = (out["BILL_AMT1"] / limit).clip(-0.5, 2.0)
    out["UTIL2"] = (out["BILL_AMT2"] / limit).clip(-0.5, 2.0)
    out["PAY_RATIO1"] = out["PAY_AMT1"] / (out["BILL_AMT2"].abs() + 1.0)
    out["PAY_RATIO2"] = out["PAY_AMT2"] / (out["BILL_AMT3"].abs() + 1.0)
    pay = out[PAY_COLS]
    out["MAX_DLQ"] = pay.max(axis=1)
    out["N_DELAY"] = (pay >= 1).sum(axis=1)
    out["MEAN_BILL"] = out[[f"BILL_AMT{i}" for i in range(1, 7)]].mean(axis=1)
    out["MEAN_PAY_AMT"] = out[[f"PAY_AMT{i}" for i in range(1, 7)]].mean(axis=1)
    out["BILL_TREND"] = out["BILL_AMT1"] - out["BILL_AMT6"]
    # Exposure proxy for the cost model: recent bill, floored at 5% of limit.
    out["EAD"] = out["BILL_AMT1"].clip(lower=0).combine(
        0.05 * out["LIMIT_BAL"], max
    )
    out["SEX_LABEL"] = out["SEX"].map({1: "Male", 2: "Female"})
    out["AGE_BAND"] = pd.cut(
        out["AGE"],
        bins=[20, 29, 39, 49, 80],
        labels=["21-29", "30-39", "40-49", "50+"],
    )
    return out


def split_frame(df: pd.DataFrame):
    """Stratified 60/20/20 train/validation/test split."""
    y = df[TARGET]
    train_val, test = train_test_split(
        df, test_size=TEST_FRACTION, stratify=y, random_state=RANDOM_STATE
    )
    relative_val = VAL_FRACTION / (1.0 - TEST_FRACTION)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        stratify=train_val[TARGET],
        random_state=RANDOM_STATE,
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def prepare_data(local_csv: Path | None = None):
    raw = load_raw_frame(local_csv=local_csv)
    cleaned = add_features(clean_frame(raw))
    return cleaned, split_frame(cleaned)
