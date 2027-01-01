"""Group fairness diagnostics for a binary credit decision."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.metrics import brier_score_loss, ks_statistic


def group_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    group: pd.Series,
    threshold: float,
) -> pd.DataFrame:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    group = pd.Series(group).astype(str).reset_index(drop=True)
    rows = []
    for g, idx in group.groupby(group).groups.items():
        ix = np.asarray(list(idx))
        yt, yp = y_true[ix], y_prob[ix]
        approve = yp < threshold
        decline = ~approve
        n = len(ix)
        n_bad = int(yt.sum())
        n_good = n - n_bad
        tpr = float(((decline) & (yt == 1)).sum() / max(n_bad, 1))  # default recall
        fpr = float(((decline) & (yt == 0)).sum() / max(n_good, 1))
        auc = float(roc_auc_score(yt, yp)) if yt.min() != yt.max() else float("nan")
        rows.append(
            {
                "group": g,
                "n": n,
                "default_rate": float(yt.mean()),
                "mean_pd": float(yp.mean()),
                "approval_rate": float(approve.mean()),
                "default_recall": tpr,
                "fpr_decline_good": fpr,
                "auc": auc,
                "ks": ks_statistic(yt, yp) if yt.min() != yt.max() else float("nan"),
                "brier": float(brier_score_loss(yt, yp)),
                "calibration_gap": float(yp.mean() - yt.mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def disparity_summary(report: pd.DataFrame) -> dict[str, float]:
    if report.empty or len(report) < 2:
        return {}
    appr = report["approval_rate"]
    # Demographic-parity ratio: min approval / max approval.
    di = float(appr.min() / appr.max()) if appr.max() else float("nan")
    return {
        "approval_rate_gap": float(appr.max() - appr.min()),
        "disparate_impact_ratio": di,
        "default_recall_gap": float(report["default_recall"].max() - report["default_recall"].min()),
        "fpr_gap": float(report["fpr_decline_good"].max() - report["fpr_decline_good"].min()),
        "auc_gap": float(report["auc"].max() - report["auc"].min()),
        "calibration_gap_range": float(
            report["calibration_gap"].max() - report["calibration_gap"].min()
        ),
    }
