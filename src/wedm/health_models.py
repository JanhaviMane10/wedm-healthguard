"""Machine-life models.

1. Remaining useful life (RUL, cutting hours) per wear part - LightGBM regression.
2. Wire-break risk for the next planned job - LightGBM classifier.
3. SHAP explanations -> which factors drive wear / breaks.

Validation is GroupKFold by machine: the model is always tested on machines it
has never seen, the honest setting for deploying at a new shop.
"""
from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import GroupKFold

from . import config
from .features import (break_feature_cols, break_risk_frame, build_features, health_feature_cols,
                       to_model_matrix)

KEYS = config.COMPONENT_KEYS
# Piece-wise linear RUL cap (standard in prognostics, e.g. C-MAPSS work): far from
# failure the exact number is neither predictable nor useful.
RUL_CAP = {k: 1.3 * config.COMPONENTS[k]["base_life_h"] for k in KEYS}

LGB_REG = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
               objective="l1", verbose=-1, random_state=config.SEED)
LGB_CLF = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=60,
               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
               verbose=-1, random_state=config.SEED)


def rul_training_frame(feat: pd.DataFrame, key: str):
    d = feat[(feat.cut_hours > 0) & feat[f"rul_{key}"].notna()]
    X = to_model_matrix(d[health_feature_cols()])
    y = d[f"rul_{key}"].clip(upper=RUL_CAP[key]).values
    return d, X, y


def cv_rul(feat: pd.DataFrame, n_splits: int = 4) -> tuple[pd.DataFrame, dict]:
    metrics, oof_all = [], {}
    for k in KEYS:
        d, X, y = rul_training_frame(feat, k)
        groups = d["machine_id"].values
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits).split(X, y, groups):
            m = lgb.LGBMRegressor(**LGB_REG).fit(X.iloc[tr], y[tr])
            oof[te] = np.clip(m.predict(X.iloc[te]), 0, None)
        near = y <= config.RUL_WARN_H[k] * 2
        # naive baseline a shop already uses: fixed interval minus hours since change
        base = np.clip(config.COMPONENTS[k]["base_life_h"] - d[f"hrs_since_{k}"].values, 0, RUL_CAP[k])
        metrics.append({
            "component": k, "rows": len(y),
            "MAE_h": mean_absolute_error(y, oof), "RMSE_h": mean_squared_error(y, oof) ** 0.5,
            "R2": r2_score(y, oof),
            "MAE_near_failure_h": mean_absolute_error(y[near], oof[near]),
            "baseline_fixed_interval_MAE_h": mean_absolute_error(y, base),
            "baseline_MAE_near_failure_h": mean_absolute_error(y[near], base[near]),
        })
        oof_all[k] = pd.DataFrame({"machine_id": groups, "day": d.day.values, "shift": d["shift"].values,
                                   "y_true": y, "y_pred": oof, "rul_raw": d[f"rul_{k}"].values,
                                   "fail": d[f"fail_{k}"].values})
    return pd.DataFrame(metrics), oof_all


def cv_break(feat: pd.DataFrame, n_splits: int = 4):
    bf = break_risk_frame(feat)
    X = to_model_matrix(bf[break_feature_cols()])
    y = bf["y_break"].values
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits).split(X, y, bf["machine_id"].values):
        m = lgb.LGBMClassifier(**LGB_CLF).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    met = {"rows": len(y), "base_rate": float(y.mean()), "ROC_AUC": roc_auc_score(y, oof),
           "PR_AUC": average_precision_score(y, oof), "Brier": brier_score_loss(y, oof)}
    return met, bf, oof


def fit_final(feat: pd.DataFrame) -> dict:
    models = {}
    for k in KEYS:
        _, X, y = rul_training_frame(feat, k)
        models[f"rul_{k}"] = lgb.LGBMRegressor(**LGB_REG).fit(X, y)
    bf = break_risk_frame(feat)
    models["break_risk"] = lgb.LGBMClassifier(**LGB_CLF).fit(
        to_model_matrix(bf[break_feature_cols()]), bf["y_break"].values)
    return models


def early_warning_backtest(oof_all: dict, years: float = config.SIM_DAYS / 365) -> pd.DataFrame:
    """Replay the out-of-fold predictions as a maintenance policy.

    Predictive policy: plan the part change at the first shift where predicted
    RUL <= critical threshold. Compare with run-to-failure (what happens when no
    one tracks it). Counts failures caught in time and life wasted by early change.
    """
    rows = []
    n_machines = next(iter(oof_all.values()))["machine_id"].nunique()
    for k, o in oof_all.items():
        crit = config.RUL_CRIT_H[k]
        caught, missed, wasted = 0, 0, []
        for _, g in o.sort_values(["machine_id", "day", "shift"]).groupby("machine_id"):
            # split into life cycles ending in a failure
            cyc = np.r_[0, np.cumsum(g["fail"].values)[:-1]]
            for _, c in g.groupby(cyc):
                if c["fail"].iloc[-1] != 1:
                    continue
                alert = c[c["y_pred"] <= crit]
                if len(alert) and alert.index[0] != c.index[-1]:
                    caught += 1
                    wasted.append(float(alert["rul_raw"].iloc[0]))
                else:
                    missed += 1
        comp = config.COMPONENTS[k]
        n = caught + missed
        unplanned_cost = comp["downtime_h"] * config.DOWNTIME_COST_INR_PER_H
        planned_cost = 0.35 * unplanned_cost          # ASSUMPTION: planned swap at shift change ~35% of the downtime
        waste_cost = np.mean(wasted) / comp["base_life_h"] * comp["part_cost_inr"] if wasted else 0
        saving = caught * (unplanned_cost - planned_cost - waste_cost)
        rows.append({"component": k, "failures": n, "caught_in_time": caught,
                     "catch_rate_pct": 100 * caught / max(n, 1),
                     "median_life_left_at_alert_h": float(np.median(wasted)) if wasted else np.nan,
                     "est_saving_inr_fleet_2yr": round(saving),
                     "est_saving_inr_per_machine_year": round(saving / n_machines / years)})
    return pd.DataFrame(rows)


def save_models(models: dict, report: dict):
    config.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, config.MODELS / "health_models.joblib")
    (config.MODELS / "health_model_report.json").write_text(json.dumps(report, indent=2, default=float))


def load_models() -> dict:
    return joblib.load(config.MODELS / "health_models.joblib")


__all__ = ["build_features", "cv_rul", "cv_break", "fit_final", "early_warning_backtest",
           "save_models", "load_models", "RUL_CAP"]
