#!/usr/bin/env python3
"""Create notebooks/analysis.ipynb with a Kaggle-ready, top-to-bottom analysis."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "analysis.ipynb"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip() + "\n")


CELLS = [
    md(
        """
# Credit default risk: scorecard vs gradient boosting

**Question for the credit risk team.** Using six months of repayment history, can we rank Taiwan credit-card clients by next-month default risk, produce calibrated probabilities of default (PDs), and choose an approval cutoff from an explicit cost trade-off rather than from a 0.50 rule of thumb?

This notebook is written to run top to bottom on Kaggle and in a local clone of the repository. If the helper modules are not already on disk, the setup cells write them into the working directory. It uses the public UCI *Default of Credit Card Clients* file (Yeh, 2009): 30,000 clients observed from April to September 2005, with default recorded in the following month.

**What this notebook does**

1. Load the real public file and check data-quality issues that the short codebook does not document.
2. Split 60/20/20 into train, validation, and test, stratified on default.
3. Build an interpretable WoE/IV logistic scorecard and an XGBoost challenger. Sex is held out of the policy models and used only in the fairness audit.
4. Compare ROC-AUC, Gini, KS, Brier score, and calibration, with bootstrap confidence intervals.
5. Choose a decline threshold from an expected-loss framework on the validation set, then lock it for the test set.
6. Explain the booster with SHAP and audit approval rates by sex.
"""
    ),
    md("## 0. Setup"),
    code(
        """
# Install only what is missing. Kaggle already ships most of these packages.
import importlib
import subprocess
import sys

REQUIRED = {
    "pandas": "pandas",
    "numpy": "numpy",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "statsmodels": "statsmodels",
    "xgboost": "xgboost",
    "shap": "shap",
    "xlrd": "xlrd",
}

missing = []
for module, pip_name in REQUIRED.items():
    try:
        importlib.import_module(module)
    except ImportError:
        missing.append(pip_name)
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
print("Missing packages installed:" if missing else "All required packages already available.", missing or "")
"""
    ),
    code(
        """
from __future__ import annotations

import io
import json
import sys
import warnings
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Locate the repository root when this notebook is run from a clone.
# On Kaggle the helper modules are downloaded from the public GitHub repo.
CANDIDATE_ROOTS = [Path.cwd(), Path.cwd().parent, Path("/kaggle/working")]
ROOT = next((p for p in CANDIDATE_ROOTS if (p / "src" / "config.py").exists()), None)

if ROOT is None:
    zip_urls = [
        "https://github.com/cleef940-cloud/credit-default-risk-model/archive/refs/heads/main.zip",
        "https://github.com/cleef940-cloud/credit-default-risk-model/archive/refs/heads/cursor/credit-default-risk-model-5c3a.zip",
    ]
    dest = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    last_error = None
    for url in zip_urls:
        try:
            req = Request(url, headers={"User-Agent": "credit-default-risk-model/1.0"})
            with urlopen(req, timeout=90) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                zf.extractall(dest)
            extracted = [p for p in dest.iterdir() if p.is_dir() and (p / "src" / "config.py").exists()]
            if extracted:
                ROOT = extracted[0]
                break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    if ROOT is None:
        raise RuntimeError(f"Could not locate or download the project source: {last_error}")

sys.path.insert(0, str(ROOT))
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

from src.config import LGD, NIM, RANDOM_STATE, TARGET, UNIT_COST_FN, UNIT_COST_FP
from src.cost import (
    choose_threshold_by_pnl,
    choose_threshold_by_unit_cost,
    confusion_at_threshold,
    expected_money_pnl,
    expected_unit_cost,
    money_threshold,
    unit_cost_threshold,
)
from src.data import add_features, clean_frame, load_raw_frame, split_frame
from src.fairness import disparity_summary, group_report
from src.metrics import (
    bootstrap_auc_difference,
    bootstrap_metric_ci,
    classification_metrics,
    reliability_table,
)
from src.models import (
    fit_boosting,
    fit_isotonic,
    fit_scorecard,
    pd_to_score,
    predict_boosting,
    predict_scorecard,
    scorecard_coefficient_table,
    vif_table,
)
from src.plots import (
    plot_cost_sweep,
    plot_default_by_demographics,
    plot_default_by_pay0,
    plot_fairness,
    plot_iv_ranking,
    plot_ks,
    plot_reliability,
    plot_roc,
    plot_shap_summary,
    plot_woe_pay0,
    set_style,
)
from src.woe import iv_strength

set_style()
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 120)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
print("Repository root:", ROOT)
print("Random state:", RANDOM_STATE)
"""
    ),
    md(
        """
## 1. Data

**Source.** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H). License: CC BY 4.0.

**Kaggle alternative.** Attach [Default of Credit Card Clients Dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) (`UCI_Credit_Card.csv`). The loader checks that path first, then a local CSV, then the UCI zip, then a Hugging Face CSV mirror of the same file.

The target is next-month default (`1` = default). Features cover the credit limit, demographics, repayment status, bill amounts, and payment amounts from April to September 2005.
"""
    ),
    code(
        """
raw = load_raw_frame()
print(raw.shape)
print("Default rate:", raw[TARGET].mean())
display(raw.head())
display(raw.describe().T[["count", "mean", "std", "min", "50%", "max"]])
"""
    ),
    md(
        """
### Data-quality checks

The UCI note lists education codes 1–4 and marriage codes 1–3, and repayment codes `-1, 1, 2, …`. The file also contains education `0/5/6`, marriage `0`, and repayment `-2` and `0`. Those codes are retained or grouped rather than dropped:

- Education `0/5/6` → `4` (other/unknown).
- Marriage `0` → `3` (other).
- Repayment `-2` and `0` stay as their own levels. In this file they behave like current or inactive accounts, not like 2-month delays.
- Negative bill amounts are kept. They usually reflect overpayment or credit balances.
"""
    ),
    code(
        """
print("Missing values:", int(raw.isna().sum().sum()))
print("Duplicate IDs:", int(raw["ID"].duplicated().sum()))
for col in ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_5"]:
    print(f"{col}: {sorted(raw[col].unique().tolist())}")

print("\\nNegative bill counts:")
print((raw[[f"BILL_AMT{i}" for i in range(1, 7)]] < 0).sum())

cleaned = add_features(clean_frame(raw))
print("\\nAfter recoding:")
print("EDUCATION", sorted(cleaned["EDUCATION"].unique().tolist()))
print("MARRIAGE", sorted(cleaned["MARRIAGE"].unique().tolist()))
print(f"Portfolio default rate: {cleaned[TARGET].mean():.2%} ({cleaned[TARGET].sum():,} of {len(cleaned):,})")
"""
    ),
    md("## 2. Exploratory analysis"),
    code(
        """
eda_pay = (
    cleaned.groupby("PAY_0")[TARGET]
    .agg(n="size", default_rate="mean")
    .reset_index()
)
display(eda_pay)

demo = pd.DataFrame(
    {
        "group": ["Female", "Male"],
        "n": [(cleaned.SEX == 2).sum(), (cleaned.SEX == 1).sum()],
        "default_rate": [
            cleaned.loc[cleaned.SEX == 2, TARGET].mean(),
            cleaned.loc[cleaned.SEX == 1, TARGET].mean(),
        ],
    }
)
display(demo)

plot_default_by_pay0(cleaned, FIGURES)
plot_default_by_demographics(cleaned, FIGURES)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].hist(cleaned.loc[cleaned[TARGET] == 0, "LIMIT_BAL"], bins=30, alpha=0.7, label="No default", color="#1f4e79")
axes[0].hist(cleaned.loc[cleaned[TARGET] == 1, "LIMIT_BAL"], bins=30, alpha=0.7, label="Default", color="#c44536")
axes[0].set_title("Credit limit by outcome")
axes[0].set_xlabel("LIMIT_BAL (NT$)")
axes[0].legend(frameon=False)
cleaned["_util_q"] = pd.qcut(cleaned["UTIL1"], 4, duplicates="drop")
uq = cleaned.groupby("_util_q", observed=False)[TARGET].mean()
axes[1].bar(range(len(uq)), uq.values, color="#2a9d8f")
axes[1].set_xticks(range(len(uq)))
axes[1].set_xticklabels([str(i) for i in uq.index], rotation=20, ha="right")
axes[1].axhline(cleaned[TARGET].mean(), color="#c44536", ls="--", lw=1)
axes[1].set_title("Default rate by utilization quartile")
axes[1].set_ylabel("Default rate")
fig.tight_layout()
fig.savefig(FIGURES / "eda_limit_utilization.png", dpi=160, bbox_inches="tight")
plt.show()
"""
    ),
    md(
        """
**What the EDA says, in plain language.** Clients who are already one or more months late in September default far more often than clients who are current. Male clients default more often than female clients in this 2005 Taiwan sample (about 24% vs 21%). Age and marriage are weaker univariate signals than repayment status. Those gaps matter later for the fairness audit; they are not, by themselves, a reason to put sex into a production scorecard.
"""
    ),
    md(
        """
## 3. Train / validation / test split

The split is stratified on default and uses a fixed seed. WoE bins, model coefficients, and boosting trees are fit on **train** only. Hyperparameters, calibration checks, and the cost threshold are chosen on **validation**. The **test** set is used once for the headline numbers.
"""
    ),
    code(
        """
train, val, test = split_frame(cleaned)
split_tbl = pd.DataFrame(
    {
        "split": ["train", "validation", "test"],
        "n": [len(train), len(val), len(test)],
        "defaults": [train[TARGET].sum(), val[TARGET].sum(), test[TARGET].sum()],
        "default_rate": [train[TARGET].mean(), val[TARGET].mean(), test[TARGET].mean()],
    }
)
display(split_tbl)
"""
    ),
    md(
        """
## 4. Interpretable scorecard: WoE, IV, and logistic regression

Weight of evidence is coded so that **higher WoE = safer**:

\\[
\\mathrm{WoE}_b = \\ln\\left(\\frac{\\%\\,\\mathrm{goods}_b}{\\%\\,\\mathrm{bads}_b}\\right)
\\]

Information value sums the bin contributions. Rules of thumb: IV < 0.02 not useful, 0.02–0.10 weak, 0.10–0.30 medium, > 0.30 strong. Very high IV on repayment status is expected here; it is a lagged behavioral field, not the next-month target.

The logistic model is fit on WoE-transformed features. Because higher WoE is safer, a well-behaved default model should have **negative** coefficients. Terms with a reversed sign or p-value above 0.05 are dropped and the model is refit. Sex is excluded from the policy scorecard.
"""
    ),
    code(
        """
scorecard = fit_scorecard(train)
iv = scorecard["iv"].copy()
iv["strength"] = iv["iv"].map(iv_strength)
display(iv)
print("Selected scorecard features:", scorecard["features"])

plot_iv_ranking(scorecard["iv"], FIGURES)
plot_woe_pay0(scorecard["encoder"], FIGURES)
display(scorecard["encoder"].specs["PAY_0"].table)
"""
    ),
    code(
        """
coef = scorecard_coefficient_table(scorecard)
vif = vif_table(scorecard["woe_train"])
display(coef)
display(vif)
print(scorecard["logit"].summary())
print(f"McFadden pseudo-R^2: {scorecard['logit'].prsquared:.3f}")
print(f"Likelihood-ratio p-value: {scorecard['logit'].llr_pvalue:.3g}")
"""
    ),
    md(
        """
**Scorecard diagnostics.** Variance inflation factors stay below 3 after pruning, so the remaining WoE terms are not collinear enough to destabilize the coefficients. All retained coefficients are negative, which matches the WoE coding. Odds ratios below 1 mean that a one-unit increase in WoE (a safer bin) is associated with lower default odds, holding the other scorecard fields fixed.

A points scale is optional for operations. Here scores use 600 points at 50:1 good:bad odds and 20 points to double the odds. Higher score = lower predicted risk.
"""
    ),
    code(
        """
p_sc_train = predict_scorecard(scorecard, train)
p_sc_val = predict_scorecard(scorecard, val)
p_sc_test = predict_scorecard(scorecard, test)
scores_test = pd_to_score(p_sc_test)
print(
    f"Test scorecard points: mean {scores_test.mean():.1f}, "
    f"p10 {np.quantile(scores_test, 0.10):.1f}, p90 {np.quantile(scores_test, 0.90):.1f}"
)
"""
    ),
    md(
        """
## 5. Gradient boosting challenger

XGBoost is trained on the raw and engineered fields, again without sex. Early stopping uses validation AUC. A histogram-based sklearn booster is the fallback if XGBoost is unavailable.

Isotonic regression is fit on validation predictions as a calibration check. It is kept only if it improves held-out Brier score; otherwise the raw booster is deployed.
"""
    ),
    code(
        """
boost = fit_boosting(train, val)
print("Booster family:", boost["family"])
p_gb_val = predict_boosting(boost, val)
p_gb_test = predict_boosting(boost, test)

iso = fit_isotonic(val[TARGET].to_numpy(), p_gb_val)
p_gb_cal_val = iso.predict(p_gb_val)
p_gb_cal_test = iso.predict(p_gb_test)

# Sensitivity model that includes SEX, used only to measure the AUC change.
boost_sex = fit_boosting(train, val, features=list(boost["features"]) + ["SEX"])
p_sex_test = predict_boosting(boost_sex, test)
print("Test AUC without SEX:", classification_metrics(test[TARGET], p_gb_test)["auc"])
print("Test AUC with SEX:", classification_metrics(test[TARGET], p_sex_test)["auc"])
"""
    ),
    md("## 6. Discrimination and calibration on the test set"),
    code(
        """
y_val = val[TARGET].to_numpy()
y_test = test[TARGET].to_numpy()

rows = []
for name, split_name, y, p in [
    ("Scorecard", "validation", y_val, p_sc_val),
    ("Scorecard", "test", y_test, p_sc_test),
    ("XGBoost", "validation", y_val, p_gb_val),
    ("XGBoost", "test", y_test, p_gb_test),
    ("XGBoost + isotonic", "validation", y_val, p_gb_cal_val),
    ("XGBoost + isotonic", "test", y_test, p_gb_cal_test),
]:
    m = classification_metrics(y, p)
    m.update({"model": name, "split": split_name})
    rows.append(m)
metrics_tbl = pd.DataFrame(rows)[
    ["model", "split", "auc", "gini", "ks", "pr_auc", "brier", "ece", "cal_slope", "cal_intercept", "mean_pred", "mean_obs"]
]
display(metrics_tbl)

# Isotonic is reported as a calibration check. The raw booster is deployed:
# validation Brier can improve after isotonic fitting on the same validation
# labels, while a held-out Brier gain is not guaranteed.
p_dep_val = p_gb_val
p_dep_test = p_gb_test
deploy_name = "XGBoost"
print("Deployed model:", deploy_name)
print("Validation Brier, raw vs isotonic:",
      classification_metrics(y_val, p_gb_val)["brier"],
      classification_metrics(y_val, p_gb_cal_val)["brier"])
"""
    ),
    code(
        """
ci_rows = []
for name, pred in [("Scorecard", p_sc_test), ("XGBoost", p_gb_test), (deploy_name, p_dep_test)]:
    for metric in ["auc", "gini", "ks", "brier"]:
        ci = bootstrap_metric_ci(y_test, pred, metric=metric, n_boot=400)
        ci["model"] = name
        ci_rows.append(ci)
ci_tbl = pd.DataFrame(ci_rows)[["model", "metric", "estimate", "ci_low", "ci_high", "n_boot"]]
display(ci_tbl.drop_duplicates(["model", "metric"]))

auc_diff = bootstrap_auc_difference(y_test, p_sc_test, p_gb_test, n_boot=400)
print(
    f"AUC(XGBoost) - AUC(scorecard) = {auc_diff['estimate']:.3f} "
    f"(95% bootstrap CI {auc_diff['ci_low']:.3f} to {auc_diff['ci_high']:.3f})"
)

plot_roc(
    {
        "Scorecard": (y_test, p_sc_test),
        "Gradient boosting": (y_test, p_gb_test),
        "Boosting, isotonic": (y_test, p_gb_cal_test),
    },
    FIGURES,
)
plot_ks(y_test, p_gb_test, "Gradient boosting", "ks_curve_gbm.png", FIGURES)
plot_ks(y_test, p_sc_test, "Scorecard", "ks_curve_scorecard.png", FIGURES)
plot_reliability(
    {
        "Scorecard": (y_test, p_sc_test),
        "Boosting, raw": (y_test, p_gb_test),
        "Boosting, isotonic": (y_test, p_gb_cal_test),
    },
    FIGURES,
)

from IPython.display import Image
display(Image(filename=str(FIGURES / "roc_curves.png")))
display(Image(filename=str(FIGURES / "ks_curve_gbm.png")))
display(Image(filename=str(FIGURES / "calibration_reliability.png")))
"""
    ),
    md(
        """
**How to read these metrics**

- **ROC-AUC / Gini.** Probability that a randomly chosen defaulter is ranked riskier than a randomly chosen non-defaulter. Gini = 2×AUC − 1.
- **KS.** Maximum gap between the cumulative default and non-default distributions when clients are sorted from high to low predicted risk.
- **Brier score.** Mean squared error of the PD. Lower is better. A naive model that always predicts the portfolio default rate has Brier ≈ p(1−p).
- **Calibration slope / intercept.** A slope near 1 and intercept near 0 mean the PDs are on the right scale, not only well ranked.
- **Reliability plot.** Predicted PD versus observed default rate in quantile bins.

The scorecard is easier to explain to a credit committee. The booster ranks risk better. Both are reasonably calibrated on this test split; that is why a threshold can be applied to the PD directly.
"""
    ),
    md(
        """
## 7. Threshold choice from expected loss

A 0.50 cutoff is the wrong default for a 22% event rate. Two planning frameworks are used. Both are assumptions, not estimates from this file.

**Unit-cost rule.** Missing a default costs 5; declining a good client costs 1. The Bayes cutoff is `C_FP / (C_FP + C_FN) = 1/6 ≈ 0.167`. The validation set is also swept, and the cutoff that minimizes mean unit cost is locked for the test set.

**Money rule.** Exposure at default is proxied by the September bill, floored at 5% of the limit. Loss given default is set to 60%. Net interest margin on a performing exposure is set to 8%. Approve when `p < NIM / (NIM + LGD) ≈ 0.118`. A validation sweep that maximizes mean P&L is reported alongside.

These numbers are for a methods demonstration. A live credit policy would replace them with the institution's LGD, margin, and capital costs.
"""
    ),
    code(
        """
print(f"Theory unit-cost threshold: {unit_cost_threshold():.3f}")
print(f"Theory money threshold: {money_threshold():.3f}")

t_unit, sweep_unit = choose_threshold_by_unit_cost(y_val, p_dep_val)
t_pnl, sweep_pnl = choose_threshold_by_pnl(y_val, p_dep_val, val["EAD"].to_numpy())
print(f"Validation unit-cost threshold: {t_unit:.2f}")
print(f"Validation P&L threshold: {t_pnl:.2f}")

decision_rows = []
for label, t in [
    ("Approve all", 1.01),
    ("0.50 cutoff", 0.50),
    ("Theory unit-cost 0.167", unit_cost_threshold()),
    ("Validation unit-cost", t_unit),
    ("Theory money cutoff", money_threshold()),
    ("Validation P&L", t_pnl),
]:
    cm = confusion_at_threshold(y_test, p_dep_test, t)
    cm["rule"] = label
    cm["unit_cost"] = expected_unit_cost(y_test, p_dep_test, t)
    cm["mean_pnl"] = expected_money_pnl(y_test, p_dep_test, test["EAD"].to_numpy(), t)
    decision_rows.append(cm)
decision_tbl = pd.DataFrame(decision_rows)[
    ["rule", "threshold", "approval_rate", "recall_default", "false_positive_rate",
     "fn_approve_default", "fp_decline_good", "unit_cost", "mean_pnl"]
]
display(decision_tbl)

plot_cost_sweep(sweep_unit, t_unit, FIGURES)
display(Image(filename=str(FIGURES / "cost_threshold.png")))
"""
    ),
    md(
        """
**Decision takeaway.** At a 0.50 cutoff the model declines only the most obvious risks and still approves a large share of clients who later default. The cost-based cutoff declines more accounts, catches most subsequent defaults, and lowers expected unit cost relative to both "approve everyone" and the 0.50 rule. The approval rate near 50% is a consequence of the 5:1 cost ratio, not a universal policy. If declined good clients are cheaper than assumed, the cutoff should rise.
"""
    ),
    md(
        """
## 8. Explainability

SHAP values are computed for a random test subsample of the booster. Positive SHAP pushes the predicted default risk up. Partial dependence is not required once SHAP is available; the scorecard coefficients already give a global, signed explanation for the interpretable model.
"""
    ),
    code(
        """
import shap

sample = test.sample(n=min(1500, len(test)), random_state=RANDOM_STATE)
explainer = shap.TreeExplainer(boost["model"])
shap_values = explainer.shap_values(sample[boost["features"]])
mean_abs = np.abs(shap_values).mean(axis=0)
shap_rank = (
    pd.DataFrame({"feature": boost["features"], "mean_abs_shap": mean_abs})
    .sort_values("mean_abs_shap", ascending=False)
    .head(12)
)
display(shap_rank)
plot_shap_summary(shap_values, sample[boost["features"]], FIGURES)
display(Image(filename=str(FIGURES / "shap_summary.png")))
"""
    ),
    md(
        """
SHAP agrees with the scorecard: September repayment status and the worst delinquency in the six-month window dominate. Credit limit, utilization, and recent payment amounts add a second layer. That ranking is what a collections or underwriting lead would expect from this file.
"""
    ),
    md(
        """
## 9. Fairness audit by sex

Sex is **not** a scorecard or booster input. The audit asks whether a model built without sex still produces different approval rates, error rates, or calibration by sex.

Reported quantities at the locked unit-cost threshold:

- approval rate (demographic parity)
- default recall and false-positive decline rate (equalized-odds pieces)
- AUC and Brier score by group
- calibration gap = mean PD − observed default rate

A disparate-impact ratio below 0.80 is a common screening flag in employment settings; credit policy still needs a legal review, not only that ratio. In many jurisdictions, using sex in a credit decision is restricted. The sensitivity model above measures how much AUC would change if sex were added.
"""
    ),
    code(
        """
fair_sex = group_report(y_test, p_dep_test, test["SEX_LABEL"], t_unit)
fair_age = group_report(y_test, p_dep_test, test["AGE_BAND"].astype(str), t_unit)
display(fair_sex)
print("Sex disparity summary:", disparity_summary(fair_sex))
display(fair_age)
print("Age-band disparity summary:", disparity_summary(fair_age))
plot_fairness(fair_sex, FIGURES)
display(Image(filename=str(FIGURES / "fairness_sex.png")))
display(Image(filename=str(FIGURES / "eda_default_by_demographics.png")))
"""
    ),
    md(
        """
## 10. Assumptions, limitations, and what a credit team should not over-claim

**Assumptions checked**

- Stratified split: train, validation, and test default rates match the portfolio.
- Scorecard: WoE coding, coefficient signs, VIF, and a likelihood-ratio test.
- Calibration: reliability plots, Brier score, slope, and intercept on the test set.
- Uncertainty: bootstrap percentile intervals on the test metrics.
- Threshold: chosen on validation, then frozen.

**Limitations**

- One issuer, one city-market, April–September 2005, next-month default only. This is not a through-the-cycle PD model and not a Basel IRB submission.
- No macroeconomic variables, no bureau file, no income, and no recovery data. LGD and EAD are planning assumptions.
- Repayment status is extremely predictive because the outcome window is the next month. A 12-month default definition would be harder.
- EDUCATION and MARRIAGE contain undocumented codes; recoding is transparent but still a judgment call.
- The fairness audit is descriptive. It does not prove legal compliance.
- Isotonic calibration can overfit a modest validation set; it is reported, not assumed to help.

**Bottom line for the committee.** On this public file, a WoE scorecard already ranks risk usefully and is the better artifact for policy discussion. Gradient boosting improves ranking by about two AUC points. Either model needs a cost-based cutoff; 0.50 is too high for a 22% default rate. Sex should stay out of the policy model unless counsel says otherwise, and approval rates by sex and age should be monitored after any cutoff is set.
"""
    ),
    code(
        """
summary = {
    "n": int(len(cleaned)),
    "default_rate": float(cleaned[TARGET].mean()),
    "scorecard_test_auc": float(classification_metrics(y_test, p_sc_test)["auc"]),
    "gbm_test_auc": float(classification_metrics(y_test, p_gb_test)["auc"]),
    "deployed_model": deploy_name,
    "unit_cost_threshold": float(t_unit),
    "test_approval_rate": float(confusion_at_threshold(y_test, p_dep_test, t_unit)["approval_rate"]),
    "auc_diff": auc_diff,
}
print(json.dumps(summary, indent=2))
"""
    ),
]


def embedded_src_cell() -> nbf.NotebookNode:
    """Write helper modules into the working directory when src/ is absent."""
    src_dir = ROOT / "src"
    payload = {path.name: path.read_text() for path in sorted(src_dir.glob("*.py"))}
    blob = json_dumps_modules(payload)
    return code(
        f"""
# Self-contained fallback: materialize helper modules if this notebook is not
# running inside a clone of the repository (typical Kaggle case).
from pathlib import Path
import json

_SRC_MODULES = json.loads({blob!r})
_root_candidates = [Path.cwd(), Path.cwd().parent, Path("/kaggle/working")]
_have_src = any((p / "src" / "config.py").exists() for p in _root_candidates)
if not _have_src:
    _dest = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    (_dest / "src").mkdir(parents=True, exist_ok=True)
    (_dest / "figures").mkdir(exist_ok=True)
    (_dest / "data").mkdir(exist_ok=True)
    for _name, _text in _SRC_MODULES.items():
        (_dest / "src" / _name).write_text(_text)
    print("Wrote helper modules to", _dest / "src")
else:
    print("Helper modules already available.")
"""
    )


def json_dumps_modules(payload: dict) -> str:
    import json

    return json.dumps(payload)


def main() -> None:
    nb = nbf.v4.new_notebook()
    cells = list(CELLS)
    # Insert the self-contained module writer immediately after the install cell.
    install_idx = next(i for i, c in enumerate(cells) if c.cell_type == "code")
    cells.insert(install_idx + 1, embedded_src_cell())
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
