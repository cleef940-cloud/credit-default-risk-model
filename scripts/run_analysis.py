#!/usr/bin/env python3
"""Run the full credit-default analysis and write figures plus a metrics JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FIGURES_DIR, LGD, NIM, TARGET, UNIT_COST_FN, UNIT_COST_FP
from src.cost import (
    choose_threshold_by_pnl,
    choose_threshold_by_unit_cost,
    confusion_at_threshold,
    expected_money_pnl,
    expected_unit_cost,
    money_threshold,
    unit_cost_threshold,
)
from src.data import prepare_data
from src.fairness import disparity_summary, group_report
from src.metrics import bootstrap_auc_difference, bootstrap_metric_ci, classification_metrics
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


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    return obj


def main() -> None:
    set_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cleaned, (train, val, test) = prepare_data()

    plot_default_by_pay0(cleaned)
    plot_default_by_demographics(cleaned)

    scorecard = fit_scorecard(train)
    plot_iv_ranking(scorecard["iv"])
    plot_woe_pay0(scorecard["encoder"])

    p_sc_val = predict_scorecard(scorecard, val)
    p_sc_test = predict_scorecard(scorecard, test)

    boost = fit_boosting(train, val)
    p_gb_val = predict_boosting(boost, val)
    p_gb_test = predict_boosting(boost, test)

    iso = fit_isotonic(val[TARGET].to_numpy(), p_gb_val)
    p_gb_cal_val = iso.predict(p_gb_val)
    p_gb_cal_test = iso.predict(p_gb_test)

    y_val = val[TARGET].to_numpy()
    y_test = test[TARGET].to_numpy()

    metrics = {
        "scorecard_val": classification_metrics(y_val, p_sc_val),
        "scorecard_test": classification_metrics(y_test, p_sc_test),
        "gbm_val": classification_metrics(y_val, p_gb_val),
        "gbm_test": classification_metrics(y_test, p_gb_test),
        "gbm_cal_val": classification_metrics(y_val, p_gb_cal_val),
        "gbm_cal_test": classification_metrics(y_test, p_gb_cal_test),
    }

    cis = {}
    for name, pred in [
        ("scorecard", p_sc_test),
        ("gbm", p_gb_test),
        ("gbm_cal", p_gb_cal_test),
    ]:
        cis[name] = {
            m: bootstrap_metric_ci(y_test, pred, metric=m, n_boot=400)
            for m in ["auc", "gini", "ks", "brier"]
        }

    plot_roc(
        {
            "Scorecard": (y_test, p_sc_test),
            "Gradient boosting": (y_test, p_gb_test),
            "Boosting, isotonic": (y_test, p_gb_cal_test),
        }
    )
    plot_ks(y_test, p_gb_cal_test, "Gradient boosting", "ks_curve_gbm.png")
    plot_ks(y_test, p_sc_test, "Scorecard", "ks_curve_scorecard.png")
    plot_reliability(
        {
            "Scorecard": (y_test, p_sc_test),
            "Boosting, raw": (y_test, p_gb_test),
            "Boosting, isotonic": (y_test, p_gb_cal_test),
        }
    )

    # Deploy the raw booster: it has the best validation AUC, and isotonic
    # recalibration on this validation sample did not improve test Brier score.
    deploy_name = "gbm"
    p_dep_val, p_dep_test = p_gb_val, p_gb_test
    auc_diff = bootstrap_auc_difference(y_test, p_sc_test, p_gb_test, n_boot=400)

    # Sensitivity: same booster with SEX included.
    sex_features = list(boost["features"]) + ["SEX"]
    boost_sex = fit_boosting(train, val, features=sex_features)
    p_sex_test = predict_boosting(boost_sex, test)
    sex_model_auc = classification_metrics(y_test, p_sex_test)["auc"]
    t_unit, sweep_unit = choose_threshold_by_unit_cost(y_val, p_dep_val)
    t_pnl, sweep_pnl = choose_threshold_by_pnl(y_val, p_dep_val, val["EAD"].to_numpy())
    t_theory_unit = unit_cost_threshold()
    t_theory_money = money_threshold()
    plot_cost_sweep(sweep_unit, t_unit)

    test_decision = {
        "unit_cost_threshold": t_unit,
        "pnl_threshold": t_pnl,
        "theory_unit": t_theory_unit,
        "theory_money": t_theory_money,
        "test_at_unit": confusion_at_threshold(y_test, p_dep_test, t_unit),
        "test_unit_cost": expected_unit_cost(y_test, p_dep_test, t_unit),
        "test_at_pnl": confusion_at_threshold(y_test, p_dep_test, t_pnl),
        "test_mean_pnl": expected_money_pnl(y_test, p_dep_test, test["EAD"].to_numpy(), t_pnl),
        "test_at_half": confusion_at_threshold(y_test, p_dep_test, 0.5),
        "test_unit_cost_half": expected_unit_cost(y_test, p_dep_test, 0.5),
        "approve_all_unit_cost": expected_unit_cost(y_test, np.zeros_like(p_dep_test), 0.5),
    }

    fair_sex = group_report(y_test, p_dep_test, test["SEX_LABEL"], t_unit)
    fair_age = group_report(y_test, p_dep_test, test["AGE_BAND"].astype(str), t_unit)
    plot_fairness(fair_sex)

    # SHAP on a test subsample
    shap_ok = False
    try:
        import shap

        sample = test.sample(n=min(1500, len(test)), random_state=42)
        explainer = shap.TreeExplainer(boost["model"])
        sv = explainer.shap_values(sample[boost["features"]])
        plot_shap_summary(sv, sample[boost["features"]])
        shap_ok = True
        mean_abs = np.abs(sv).mean(axis=0)
        shap_rank = (
            pd.DataFrame({"feature": boost["features"], "mean_abs_shap": mean_abs})
            .sort_values("mean_abs_shap", ascending=False)
            .head(12)
        )
    except Exception as exc:  # noqa: BLE001
        shap_rank = pd.DataFrame({"error": [str(exc)]})

    coef = scorecard_coefficient_table(scorecard)
    vif = vif_table(scorecard["woe_train"])
    scores = pd_to_score(p_sc_test)

    iv = scorecard["iv"].copy()
    iv["strength"] = iv["iv"].map(iv_strength)

    results = {
        "n_total": int(len(cleaned)),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "default_rate": float(cleaned[TARGET].mean()),
        "default_rate_male": float(cleaned.loc[cleaned["SEX"] == 1, TARGET].mean()),
        "default_rate_female": float(cleaned.loc[cleaned["SEX"] == 2, TARGET].mean()),
        "n_male": int((cleaned["SEX"] == 1).sum()),
        "n_female": int((cleaned["SEX"] == 2).sum()),
        "scorecard_features": scorecard["features"],
        "boost_family": boost["family"],
        "deploy_name": deploy_name,
        "auc_diff_gbm_minus_scorecard": auc_diff,
        "gbm_with_sex_test_auc": sex_model_auc,
        "metrics": metrics,
        "bootstrap_ci": cis,
        "decision": test_decision,
        "fairness_sex": fair_sex,
        "fairness_sex_gap": disparity_summary(fair_sex),
        "fairness_age": fair_age,
        "fairness_age_gap": disparity_summary(fair_age),
        "scorecard_coef": coef,
        "vif": vif,
        "iv": iv,
        "shap_ok": shap_ok,
        "shap_rank": shap_rank,
        "score_test_mean": float(np.mean(scores)),
        "score_test_p10": float(np.quantile(scores, 0.10)),
        "score_test_p90": float(np.quantile(scores, 0.90)),
        "assumptions": {"LGD": LGD, "NIM": NIM, "UNIT_COST_FN": UNIT_COST_FN, "UNIT_COST_FP": UNIT_COST_FP},
        "logit_summary": str(scorecard["logit"].summary()),
        "pseudo_r2": float(scorecard["logit"].prsquared),
        "llr_pvalue": float(scorecard["logit"].llr_pvalue),
    }

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(_jsonable(results), indent=2))
    print(json.dumps(_jsonable({k: results[k] for k in [
        "n_total", "default_rate", "scorecard_features", "boost_family",
        "metrics", "decision", "fairness_sex_gap", "shap_ok",
        "auc_diff_gbm_minus_scorecard", "gbm_with_sex_test_auc", "scorecard_features"
    ]}), indent=2))
    print("Wrote", out / "metrics.json")
    print(coef.to_string(index=False))
    print(vif.to_string(index=False))
    print(iv.to_string(index=False))
    print(fair_sex.to_string(index=False))
    if shap_ok:
        print(shap_rank.to_string(index=False))


if __name__ == "__main__":
    main()
