"""Discrimination, calibration, and uncertainty metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)

from src.config import RANDOM_STATE


def gini_from_auc(auc: float) -> float:
    return 2.0 * auc - 1.0


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    n_bad = y_sorted.sum()
    n_good = len(y_sorted) - n_bad
    if n_bad == 0 or n_good == 0:
        return float("nan")
    cdf_bad = np.cumsum(y_sorted) / n_bad
    cdf_good = np.cumsum(1 - y_sorted) / n_good
    return float(np.max(np.abs(cdf_bad - cdf_good)))


def ks_curve(y_true: np.ndarray, y_score: np.ndarray) -> pd.DataFrame:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    scores = y_score[order]
    n_bad = max(int(y_sorted.sum()), 1)
    n_good = max(int((1 - y_sorted).sum()), 1)
    cdf_bad = np.cumsum(y_sorted) / n_bad
    cdf_good = np.cumsum(1 - y_sorted) / n_good
    pct = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
    return pd.DataFrame(
        {
            "pct_population": pct,
            "cdf_bad": cdf_bad,
            "cdf_good": cdf_good,
            "ks": np.abs(cdf_bad - cdf_good),
            "score": scores,
        }
    )


def calibration_slope_intercept(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Logistic recalibration: y ~ intercept + slope * logit(p)."""
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    # Unpenalized fit for a calibration diagnostic.
    try:
        model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        model.fit(logit, y_true)
    except (TypeError, ValueError):
        try:
            model = LogisticRegression(alpha=1e-12, solver="lbfgs", max_iter=1000)
        except TypeError:
            model = LogisticRegression(C=1e12, solver="lbfgs", max_iter=1000)
        model.fit(logit, y_true)
    slope = float(model.coef_[0][0])
    intercept = float(model.intercept_[0])
    return slope, intercept


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = idx == b
        if not np.any(mask):
            continue
        ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def reliability_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, qs))
    if len(edges) < 3:
        edges = np.array([0.0, 1.0])
    cats = pd.cut(y_prob, bins=edges, include_lowest=True, duplicates="drop")
    rows = []
    for interval, idx in pd.Series(cats).groupby(cats, observed=False).groups.items():
        if len(idx) == 0:
            continue
        rows.append(
            {
                "bin": str(interval),
                "n": int(len(idx)),
                "mean_pred": float(y_prob[idx].mean()),
                "mean_obs": float(y_true[idx].mean()),
            }
        )
    return pd.DataFrame(rows)


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    auc = float(roc_auc_score(y_true, y_prob))
    slope, intercept = calibration_slope_intercept(y_true, y_prob)
    return {
        "auc": auc,
        "gini": gini_from_auc(auc),
        "ks": ks_statistic(y_true, y_prob),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "mean_pred": float(y_prob.mean()),
        "mean_obs": float(y_true.mean()),
    }


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "auc",
    n_boot: int = 500,
    alpha: float = 0.05,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if yt.min() == yt.max():
            continue
        if metric == "auc":
            stats.append(roc_auc_score(yt, yp))
        elif metric == "gini":
            stats.append(gini_from_auc(roc_auc_score(yt, yp)))
        elif metric == "ks":
            stats.append(ks_statistic(yt, yp))
        elif metric == "brier":
            stats.append(brier_score_loss(yt, yp))
        else:
            raise ValueError(metric)
    stats = np.asarray(stats, dtype=float)
    point = classification_metrics(y_true, y_prob)[metric]
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {
        "metric": metric,
        "estimate": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(len(stats)),
    }


def bootstrap_auc_difference(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 500,
    alpha: float = 0.05,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Percentile bootstrap CI for AUC(b) - AUC(a) on paired predictions."""
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true).astype(int)
    p_a = np.asarray(p_a).astype(float)
    p_b = np.asarray(p_b).astype(float)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        diffs.append(roc_auc_score(yt, p_b[idx]) - roc_auc_score(yt, p_a[idx]))
    diffs = np.asarray(diffs, dtype=float)
    point = float(roc_auc_score(y_true, p_b) - roc_auc_score(y_true, p_a))
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {
        "estimate": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(len(diffs)),
        "share_positive": float((diffs > 0).mean()),
    }


def roc_points(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr})
