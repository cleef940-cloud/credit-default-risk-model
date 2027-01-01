# Credit default risk: scorecard vs gradient boosting

A credit-risk team needs more than a classifier. It needs a ranked probability of default, a check that those probabilities are calibrated, a decline cutoff tied to the cost of missing a default versus turning away a good client, and a fairness review before the score is used. This project builds that workflow on a real public file of 30,000 Taiwan credit-card clients and compares an interpretable WoE scorecard with gradient boosting.

## Dataset

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H). License: CC BY 4.0.

- UCI page: [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- Observation window: April–September 2005; target = default in the following month
- 30,000 clients, 22.12% default (6,636 / 30,000)
- A CSV copy is in `data/uci_credit_default.csv` (about 2.9 MB). `python scripts/download_data.py` refreshes it from the UCI zip.

On Kaggle, attach [Default of Credit Card Clients Dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) (`UCI_Credit_Card.csv`). If that file is not attached, the notebook downloads the UCI zip.

## Methods

1. Recode undocumented education codes `0/5/6` and marriage code `0`; keep repayment codes `-2` and `0`.
2. Stratified 60/20/20 train / validation / test split (18,000 / 6,000 / 6,000). Default rates match at 22.12%.
3. Scorecard: quantile and categorical WoE bins fit on train, information value, correlation and sign checks, then logistic regression. Sex is excluded from the policy models.
4. Challenger: XGBoost with early stopping on validation AUC. Isotonic calibration is reported as a check.
5. Test metrics: ROC-AUC, Gini, KS, PR-AUC, Brier score, calibration slope/intercept, reliability plot. Uncertainty is a 400-draw bootstrap percentile interval.
6. Threshold: validation sweep under a 5:1 unit-cost rule (missed default vs declined good client), plus a money rule with LGD = 60% and margin = 8%.
7. Explainability: scorecard odds ratios and SHAP values for the booster.
8. Fairness: approval rate, default recall, AUC, and calibration by sex and age band at the locked cutoff.

## Key results

Headline numbers are from the held-out test set in `notebooks/analysis.ipynb`.

| Model | ROC-AUC (95% CI) | Gini | KS | Brier |
| --- | --- | --- | --- | --- |
| WoE logistic scorecard | 0.762 (0.747–0.778) | 0.523 | 0.398 | 0.139 |
| XGBoost | 0.782 (0.768–0.797) | 0.564 | 0.430 | 0.135 |

XGBoost ranks risk better by 0.020 AUC (bootstrap 95% CI 0.013–0.027). Adding sex to the booster changes test AUC only from 0.782 to 0.782.

Both models are usable as PDs on this split. Test calibration slopes are 0.93 (scorecard) and 0.95 (XGBoost). Isotonic regression improved validation Brier score but did not improve test Brier score (0.1346 vs 0.1345), so the raw booster is the deployed model.

The scorecard keeps ten WoE terms after pruning. The largest effects are September repayment status (odds ratio 0.53 per +1 WoE, 95% CI 0.50–0.55) and worst delinquency in the six-month window (OR 0.73, 95% CI 0.68–0.78). All retained VIFs are below 2.7. McFadden pseudo-R² is 0.184.

A 0.50 cutoff is a poor operating point for a 22% default rate: on the test set it approves 87.9% of clients and catches only 36.7% of subsequent defaults. The validation unit-cost minimum is 0.15. On the test set that cutoff approves 51.4% of clients, catches 78.6% of defaults, and lowers mean unit cost from 1.11 (approve everyone) and 0.74 (0.50 cutoff) to 0.55.

At that cutoff, female approval is 52.3% and male approval is 50.0% (disparate-impact ratio 0.96). Observed default rates in the test set are 21.3% and 23.4%. Age-band approval ranges from 47.0% (50+) to 54.6% (30–39).

![ROC curves on the test set](figures/roc_curves.png)

![Reliability plot](figures/calibration_reliability.png)

![Cost curve for the decline threshold](figures/cost_threshold.png)

![SHAP summary for the booster](figures/shap_summary.png)

## Limitations and assumptions checked

- One issuer and one next-month outcome in 2005. This is not a through-the-cycle or Basel IRB model.
- LGD, margin, EAD, and the 5:1 cost ratio are planning assumptions, not estimates from this file.
- Repayment status is extremely predictive because the outcome is next month. IV above 0.5 on `PAY_0` is a strong lagged behavior field, not target leakage.
- Scorecard checks: coefficient signs after WoE coding, VIF, and a likelihood-ratio test. Calibration is checked with a reliability plot, Brier score, slope, and intercept.
- The fairness audit is descriptive. It is not a legal opinion. Sex stays out of the policy model.
- Bootstrap intervals describe sampling variation on this test split. They do not cover regime change.

## Reproduce

```bash
python3 -m pip install -r requirements.txt
python3 scripts/download_data.py          # optional if data/uci_credit_default.csv is present
python3 scripts/run_analysis.py           # figures + console metrics
python3 -m jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

Or `make install && make analysis && make notebook`.

The executed notebook is the main report. Helper code lives in `src/`. Kaggle metadata is in `kaggle/kernel-metadata.json` (replace `KAGGLE_USERNAME`). Internet is enabled so the notebook can fetch the UCI file if the Kaggle dataset is not attached.

## Skills demonstrated

- Credit-risk framing: PD, ranking vs calibration, and a cost-based cutoff
- WoE/IV scorecard development with odds ratios and collinearity checks
- Gradient boosting with a locked train/validation/test protocol
- ROC-AUC, Gini, KS, Brier score, reliability plots, and bootstrap intervals
- SHAP explanations and a sex/age fairness audit
- Reproducible Python on a real public dataset, with a Kaggle-ready notebook
