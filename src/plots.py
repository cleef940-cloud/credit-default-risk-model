"""Publication-style figures for the credit-risk report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR
from src.metrics import ks_curve, reliability_table, roc_points

PALETTE = {
    "navy": "#1f4e79",
    "teal": "#2a9d8f",
    "rust": "#c44536",
    "gold": "#d4a017",
    "slate": "#4a5568",
    "light": "#e6eef5",
}


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "font.size": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def savefig(fig: plt.Figure, name: str, figures_dir: Path | None = None) -> Path:
    out_dir = Path(figures_dir) if figures_dir is not None else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_default_by_pay0(df: pd.DataFrame, figures_dir: Path | None = None) -> Path:
    tab = (
        df.groupby("PAY_0")["default"]
        .agg(default_rate="mean", n="size")
        .reset_index()
        .sort_values("PAY_0")
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(tab["PAY_0"].astype(str), tab["default_rate"], color=PALETTE["navy"])
    ax.axhline(df["default"].mean(), color=PALETTE["rust"], ls="--", lw=1.2, label="Portfolio default rate")
    ax.set_xlabel("Repayment status in September 2005 (PAY_0)")
    ax.set_ylabel("Default rate next month")
    ax.set_title("Recent delinquency is the strongest univariate risk signal")
    ax.set_ylim(0, 0.92)
    ax.legend(frameon=False)
    for x, r, n in zip(tab["PAY_0"].astype(str), tab["default_rate"], tab["n"]):
        ax.text(x, r + 0.015, f"{r:.0%}", ha="center", va="bottom", fontsize=8, color=PALETTE["slate"])
    return savefig(fig, "eda_default_by_pay0.png", figures_dir)


def plot_default_by_demographics(df: pd.DataFrame, figures_dir: Path | None = None) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    specs = [
        ("SEX_LABEL", "Sex"),
        ("EDUCATION", "Education (recoded)"),
        ("AGE_BAND", "Age band"),
    ]
    for ax, (col, title) in zip(axes, specs):
        tab = df.groupby(col, observed=False)["default"].mean()
        ax.bar(tab.index.astype(str), tab.values, color=PALETTE["teal"])
        ax.axhline(df["default"].mean(), color=PALETTE["rust"], ls="--", lw=1)
        ax.set_title(title)
        ax.set_ylabel("Default rate" if ax is axes[0] else "")
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Default rates differ by demographic group", y=1.03, fontsize=12, fontweight="semibold")
    return savefig(fig, "eda_default_by_demographics.png", figures_dir)


def plot_iv_ranking(iv: pd.DataFrame, figures_dir: Path | None = None) -> Path:
    tab = iv.sort_values("iv", ascending=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    colors = [PALETTE["navy"] if v >= 0.1 else PALETTE["gold"] if v >= 0.02 else PALETTE["slate"] for v in tab["iv"]]
    ax.barh(tab["feature"], tab["iv"], color=colors)
    ax.axvline(0.02, color=PALETTE["slate"], ls=":", lw=1, label="IV 0.02")
    ax.axvline(0.10, color=PALETTE["teal"], ls=":", lw=1, label="IV 0.10")
    ax.set_xlabel("Information value")
    ax.set_title("Information value on the training sample")
    ax.legend(frameon=False, loc="lower right")
    return savefig(fig, "iv_ranking.png", figures_dir)


def plot_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], figures_dir: Path | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["rust"], PALETTE["gold"]]
    for (name, (y, p)), color in zip(curves.items(), colors):
        roc = roc_points(y, p)
        auc = np.trapezoid(roc["tpr"], roc["fpr"]) if hasattr(np, "trapezoid") else np.trapz(roc["tpr"], roc["fpr"])
        ax.plot(roc["fpr"], roc["tpr"], color=color, lw=2, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=PALETTE["slate"], ls="--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the held-out test set")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return savefig(fig, "roc_curves.png", figures_dir)


def plot_ks(y: np.ndarray, p: np.ndarray, title: str, filename: str, figures_dir: Path | None = None) -> Path:
    curve = ks_curve(y, p)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(curve["pct_population"], curve["cdf_bad"], color=PALETTE["rust"], lw=2, label="Cumulative defaults")
    ax.plot(curve["pct_population"], curve["cdf_good"], color=PALETTE["navy"], lw=2, label="Cumulative non-defaults")
    i = int(curve["ks"].idxmax())
    ax.vlines(curve.loc[i, "pct_population"], curve.loc[i, "cdf_good"], curve.loc[i, "cdf_bad"], color=PALETTE["gold"], lw=2)
    ax.set_xlabel("Share of clients, highest predicted risk first")
    ax.set_ylabel("Cumulative share")
    ax.set_title(f"{title} (KS {curve['ks'].max():.3f})")
    ax.legend(frameon=False)
    return savefig(fig, filename, figures_dir)


def plot_reliability(series: dict[str, tuple[np.ndarray, np.ndarray]], figures_dir: Path | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["rust"]]
    ax.plot([0, 1], [0, 1], color=PALETTE["slate"], ls="--", lw=1, label="Perfect calibration")
    for (name, (y, p)), color in zip(series.items(), colors):
        tab = reliability_table(y, p, n_bins=10)
        ax.plot(tab["mean_pred"], tab["mean_obs"], marker="o", color=color, lw=1.8, label=name)
    ax.set_xlabel("Mean predicted probability of default")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Reliability plot on the test set")
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return savefig(fig, "calibration_reliability.png", figures_dir)


def plot_cost_sweep(table: pd.DataFrame, chosen: float, figures_dir: Path | None = None) -> Path:
    fig, ax1 = plt.subplots(figsize=(7.2, 4.8))
    ax1.plot(table["threshold"], table["unit_cost"], color=PALETTE["navy"], lw=2, label="Mean unit cost")
    ax1.axvline(chosen, color=PALETTE["rust"], ls="--", lw=1.3, label=f"Chosen threshold {chosen:.2f}")
    ax1.set_xlabel("Decline if predicted PD ≥ threshold")
    ax1.set_ylabel("Mean unit cost per client")
    ax2 = ax1.twinx()
    ax2.plot(table["threshold"], table["approval_rate"], color=PALETTE["teal"], lw=1.6, label="Approval rate")
    ax2.set_ylabel("Approval rate")
    ax1.set_title("Validation cost curve for the deployed model")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    return savefig(fig, "cost_threshold.png", figures_dir)


def plot_shap_summary(shap_values, features: pd.DataFrame, figures_dir: Path | None = None) -> Path:
    import shap

    fig = plt.figure(figsize=(7.4, 5.4))
    shap.summary_plot(shap_values, features, show=False, max_display=12)
    plt.title("SHAP values for the gradient boosting model")
    return savefig(fig, "shap_summary.png", figures_dir)


def plot_fairness(report: pd.DataFrame, figures_dir: Path | None = None) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.8))
    metrics = [
        ("default_rate", "Observed default rate"),
        ("approval_rate", "Approval rate"),
        ("mean_pd", "Mean predicted PD"),
    ]
    for ax, (col, title) in zip(axes, metrics):
        ax.bar(report["group"], report[col], color=PALETTE["navy"])
        ax.set_title(title)
        ax.set_ylim(0, max(0.70, float(report[col].max()) * 1.25))
    fig.suptitle("Fairness audit by sex at the chosen threshold", y=1.03, fontsize=12, fontweight="semibold")
    return savefig(fig, "fairness_sex.png", figures_dir)


def plot_woe_pay0(encoder, figures_dir: Path | None = None) -> Path:
    spec = encoder.specs["PAY_0"]
    tab = spec.table.copy()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.bar(tab["bin"].astype(str), tab["woe"], color=PALETTE["navy"])
    ax.axhline(0, color=PALETTE["slate"], lw=1)
    ax.set_xlabel("PAY_0 bin")
    ax.set_ylabel("Weight of evidence (higher = safer)")
    ax.set_title(f"WoE for September repayment status (IV {spec.iv:.3f})")
    ax.tick_params(axis="x", rotation=0)
    return savefig(fig, "woe_pay0.png", figures_dir)
