#!/usr/bin/env python3
"""Download the UCI Default of Credit Card Clients data and write a CSV copy."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR, HF_CSV_URL, LOCAL_CSV, UCI_ZIP_URL  # noqa: E402

UCI_XLS_NAME = "default of credit card clients.xls"


def _read_url(url: str, timeout: int = 90) -> bytes:
    req = Request(url, headers={"User-Agent": "credit-default-risk-model/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def load_from_uci_zip() -> pd.DataFrame:
    raw = _read_url(UCI_ZIP_URL)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".xls")]
        if not names:
            raise FileNotFoundError("UCI archive did not contain an .xls file")
        with zf.open(names[0]) as fh:
            df = pd.read_excel(fh, header=1, engine="xlrd")
    return df


def load_from_hf_csv() -> pd.DataFrame:
    raw = _read_url(HF_CSV_URL)
    return pd.read_csv(io.BytesIO(raw))


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "default payment next month": "default",
        "default.payment.next.month": "default",
        "PAY_1": "PAY_0",
    }
    out = df.rename(columns=rename).copy()
    if "ID" not in out.columns:
        out.insert(0, "ID", range(1, len(out) + 1))
    expected_target = "default"
    if expected_target not in out.columns:
        raise ValueError(f"Target column not found. Columns: {list(out.columns)}")
    return out


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        df = load_from_uci_zip()
        source = UCI_ZIP_URL
    except Exception as exc:  # noqa: BLE001
        print(f"UCI download failed ({exc}); trying Hugging Face CSV mirror")
        df = load_from_hf_csv()
        source = HF_CSV_URL
    df = standardize(df)
    df.to_csv(LOCAL_CSV, index=False)
    print(f"Wrote {LOCAL_CSV} ({len(df):,} rows) from {source}")


if __name__ == "__main__":
    main()
