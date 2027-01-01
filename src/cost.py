"""Threshold selection under an expected-loss / cost framework."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LGD, NIM, UNIT_COST_FN, UNIT_COST_FP


def unit_cost_threshold(c_fn: float = UNIT_COST_FN, c_fp: float = UNIT_COST_FP) -> float:
    """Bayes threshold for 0-1 decisions with constant costs: p* = C_FP / (C_FP + C_FN)."""
    return float(c_fp / (c_fp + c_fn))


def money_threshold(lgd: float = LGD, nim: float = NIM) -> float:
    """Approve if p * LGD < (1-p) * NIM, i.e. p < NIM / (NIM + LGD)."""
    return float(nim / (nim + lgd))


def confusion_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    decline = np.asarray(y_prob) >= threshold
    approve = ~decline
    tp = int(((decline) & (y_true == 1)).sum())  # correctly declined defaulters
    fp = int(((decline) & (y_true == 0)).sum())  # declined good clients
    tn = int(((approve) & (y_true == 0)).sum())
    fn = int(((approve) & (y_true == 1)).sum())
    n = len(y_true)
    return {
        "threshold": float(threshold),
        "n": n,
        "approval_rate": float(approve.mean()),
        "tp_decline_default": tp,
        "fp_decline_good": fp,
        "tn_approve_good": tn,
        "fn_approve_default": fn,
        "precision_decline": tp / max(tp + fp, 1),
        "recall_default": tp / max(tp + fn, 1),
        "false_positive_rate": fp / max(fp + tn, 1),
    }


def expected_unit_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    c_fn: float = UNIT_COST_FN,
    c_fp: float = UNIT_COST_FP,
) -> float:
    cm = confusion_at_threshold(y_true, y_prob, threshold)
    return (c_fn * cm["fn_approve_default"] + c_fp * cm["fp_decline_good"]) / cm["n"]


def expected_money_pnl(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ead: np.ndarray,
    threshold: float,
    lgd: float = LGD,
    nim: float = NIM,
) -> float:
    """Mean P&L per client if we approve when p < threshold.

    Performing approved accounts earn NIM * EAD. Defaulting approved accounts
    lose LGD * EAD. Declined accounts contribute 0.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    ead = np.asarray(ead).astype(float)
    approve = y_prob < threshold
    pnl = np.zeros(len(y_true), dtype=float)
    pnl[approve & (y_true == 0)] = nim * ead[approve & (y_true == 0)]
    pnl[approve & (y_true == 1)] = -lgd * ead[approve & (y_true == 1)]
    return float(pnl.mean())


def sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ead: np.ndarray | None = None,
    grid: np.ndarray | None = None,
) -> pd.DataFrame:
    if grid is None:
        grid = np.round(np.linspace(0.02, 0.80, 79), 4)
    rows = []
    for t in grid:
        row = confusion_at_threshold(y_true, y_prob, t)
        row["unit_cost"] = expected_unit_cost(y_true, y_prob, t)
        if ead is not None:
            row["mean_pnl"] = expected_money_pnl(y_true, y_prob, ead, t)
        rows.append(row)
    return pd.DataFrame(rows)


def choose_threshold_by_unit_cost(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, pd.DataFrame]:
    table = sweep_thresholds(y_true, y_prob)
    best = table.loc[table["unit_cost"].idxmin()]
    return float(best["threshold"]), table


def choose_threshold_by_pnl(
    y_true: np.ndarray, y_prob: np.ndarray, ead: np.ndarray
) -> tuple[float, pd.DataFrame]:
    table = sweep_thresholds(y_true, y_prob, ead=ead)
    best = table.loc[table["mean_pnl"].idxmax()]
    return float(best["threshold"]), table
