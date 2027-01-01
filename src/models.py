"""Scorecard logistic regression and gradient boosting models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.config import GBM_FEATURES, RANDOM_STATE, SCORE_BASE, SCORE_BASE_ODDS, SCORE_PDO, TARGET
from src.woe import WoeEncoder


CATEGORICAL_SCORECARD = ["EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
CONTINUOUS_SCORECARD = [
    "LIMIT_BAL",
    "AGE",
    "UTIL1",
    "PAY_RATIO1",
    "MAX_DLQ",
    "N_DELAY",
    "MEAN_BILL",
    "MEAN_PAY_AMT",
]


def make_logistic(**kwargs) -> LogisticRegression:
    params = dict(solver="lbfgs", max_iter=3000, random_state=RANDOM_STATE)
    params.update(kwargs)
    try:
        return LogisticRegression(alpha=1.0, **params)
    except TypeError:
        return LogisticRegression(C=1.0, **params)


def select_scorecard_features(encoder: WoeEncoder, min_iv: float = 0.02, max_corr: float = 0.75) -> list[str]:
    iv = encoder.iv_table()
    keep = iv.loc[iv["iv"] >= min_iv, "feature"].tolist()
    if not keep:
        keep = iv["feature"].head(8).tolist()
    return keep


def drop_correlated_woe(woe_train: pd.DataFrame, iv_table: pd.DataFrame, max_corr: float = 0.75) -> list[str]:
    order = iv_table.sort_values("iv", ascending=False)["feature"].tolist()
    selected: list[str] = []
    corr = woe_train[order].corr().abs()
    for feat in order:
        if feat not in woe_train.columns:
            continue
        if any(corr.loc[feat, s] > max_corr for s in selected):
            continue
        selected.append(feat)
    return selected


def fit_scorecard(train: pd.DataFrame, min_iv: float = 0.02, max_corr: float = 0.70):
    y = train[TARGET]
    encoder = WoeEncoder(CATEGORICAL_SCORECARD, CONTINUOUS_SCORECARD, n_bins=6)
    encoder.fit(train, y)
    iv = encoder.iv_table()
    candidates = iv.loc[iv["iv"] >= min_iv, "feature"].tolist()
    woe_all = encoder.transform(train, candidates)
    selected = drop_correlated_woe(woe_all, iv[iv["feature"].isin(candidates)], max_corr=max_corr)
    woe_train = encoder.transform(train, selected)
    selected, logit = _fit_and_prune(woe_train, y, selected)
    woe_train = encoder.transform(train, selected)
    sk = make_logistic()
    sk.fit(woe_train, y)
    return {
        "encoder": encoder,
        "features": selected,
        "iv": iv,
        "logit": logit,
        "sklearn": sk,
        "woe_train": woe_train,
    }


def _fit_and_prune(woe: pd.DataFrame, y: pd.Series, features: list[str], max_p: float = 0.05):
    """Drop WoE terms with the wrong sign or weak evidence, then refit.

    WoE is coded so that higher values are safer, so a positive coefficient on a
    WoE term is treated as a sign reversal, usually from collinearity.
    """
    remaining = list(features)
    logit = None
    while remaining:
        x_sm = sm.add_constant(woe[remaining], has_constant="add")
        logit = sm.Logit(y, x_sm).fit(disp=False, maxiter=200)
        coefs = logit.params.drop("const")
        pvals = logit.pvalues.drop("const")
        bad_sign = coefs[coefs > 0].index.tolist()
        weak = pvals[pvals > max_p].index.tolist()
        drop = bad_sign or weak
        if not drop:
            break
        # Drop the worst offender first: wrong sign, then largest p-value.
        if bad_sign:
            victim = coefs[bad_sign].idxmax()
        else:
            victim = pvals[weak].idxmax()
        remaining.remove(victim)
    if not remaining:
        raise RuntimeError("Scorecard pruning removed every candidate feature")
    x_sm = sm.add_constant(woe[remaining], has_constant="add")
    logit = sm.Logit(y, x_sm).fit(disp=False, maxiter=200)
    return remaining, logit


def predict_scorecard(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    woe = bundle["encoder"].transform(df, bundle["features"])
    x_sm = sm.add_constant(woe, has_constant="add")
    return np.asarray(bundle["logit"].predict(x_sm), dtype=float)


def scorecard_coefficient_table(bundle: dict) -> pd.DataFrame:
    logit = bundle["logit"]
    rows = []
    conf = logit.conf_int()
    for name in logit.params.index:
        coef = float(logit.params[name])
        se = float(logit.bse[name])
        pval = float(logit.pvalues[name])
        lo, hi = float(conf.loc[name, 0]), float(conf.loc[name, 1])
        # WoE is coded so higher = safer; a negative coefficient on WoE means
        # safer bins reduce default odds. Report odds ratio per +1 WoE unit.
        rows.append(
            {
                "term": name,
                "coef": coef,
                "std_err": se,
                "z": coef / se if se else np.nan,
                "p_value": pval,
                "odds_ratio": float(np.exp(coef)),
                "or_ci_low": float(np.exp(lo)),
                "or_ci_high": float(np.exp(hi)),
            }
        )
    return pd.DataFrame(rows)


def vif_table(woe: pd.DataFrame) -> pd.DataFrame:
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    x = sm.add_constant(woe, has_constant="add")
    rows = []
    for i, name in enumerate(x.columns):
        if name == "const":
            continue
        rows.append({"feature": name, "vif": float(variance_inflation_factor(x.values, i))})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def pd_to_score(p_default: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p_default, dtype=float), 1e-6, 1 - 1e-6)
    odds_good = (1 - p) / p
    factor = SCORE_PDO / np.log(2)
    offset = SCORE_BASE - factor * np.log(SCORE_BASE_ODDS)
    return offset + factor * np.log(odds_good)


def fit_xgboost(train: pd.DataFrame, val: pd.DataFrame, features: list[str] | None = None):
    import xgboost as xgb

    feats = features or GBM_FEATURES
    model = xgb.XGBClassifier(
        n_estimators=600,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=20,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=4,
        tree_method="hist",
        early_stopping_rounds=40,
    )
    model.fit(
        train[feats],
        train[TARGET],
        eval_set=[(val[feats], val[TARGET])],
        verbose=False,
    )
    return model, feats


def fit_hist_gbm(train: pd.DataFrame, features: list[str] | None = None):
    from sklearn.ensemble import HistGradientBoostingClassifier

    feats = features or GBM_FEATURES
    model = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=400,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )
    model.fit(train[feats], train[TARGET])
    return model, feats


def fit_boosting(train: pd.DataFrame, val: pd.DataFrame, features: list[str] | None = None):
    try:
        model, feats = fit_xgboost(train, val, features)
        return {"model": model, "features": feats, "family": "xgboost"}
    except Exception:
        model, feats = fit_hist_gbm(train, features)
        return {"model": model, "features": feats, "family": "hist_gbm"}


def predict_boosting(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    return bundle["model"].predict_proba(df[bundle["features"]])[:, 1]


def fit_isotonic(y_val: np.ndarray, p_val: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)
    iso.fit(p_val, y_val)
    return iso
