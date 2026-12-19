"""Cut-quality model for wire EDM of D2 tool steel.

Learns ON, OFF, SV, WT -> Ra, kerf, power, MRR from the published L16 data of
Afridi et al. (2025). With only 16 runs we compare three small-data models with
leave-one-out cross-validation (LOOCV) and keep the best per response:

* RSM   - quadratic response surface (what the paper itself used), ridge-regularised
* GP    - Gaussian process with ARD Matern kernel (gives uncertainty bands)
* RF    - random forest (non-parametric baseline)

MRR spans an order of magnitude, so it is modelled in log space.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from . import config

FEATURES = ["on_us", "off_us", "sv_v", "wt_n"]
TARGETS = ["ra_um", "kerf_um", "power_w", "mrr_mm3_s"]
LOG_TARGETS = {"mrr_mm3_s"}

# Out-of-sample check: the paper's RSM-optimised confirmation run, which is NOT
# one of the 16 training rows (Afridi et al. 2025).
PAPER_CONFIRMATION = {
    "inputs": {"on_us": 5.5, "off_us": 10.0, "sv_v": 50.0, "wt_n": 9.0},
    "measured": {"ra_um": 1.126, "kerf_um": 296.0, "power_w": 2289.0, "mrr_mm3_s": 0.0125},
}


def load_d2_data() -> pd.DataFrame:
    return pd.read_csv(config.DATA_RAW / "afridi2025_d2_wedm.csv")


def candidate_models() -> dict:
    gp_kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=[1.0] * 4, length_scale_bounds=(1e-1, 1e2), nu=2.5
    ) + WhiteKernel(1e-2, (1e-6, 1e0))
    return {
        "RSM": make_pipeline(
            StandardScaler(), PolynomialFeatures(2, include_bias=False), RidgeCV(alphas=np.logspace(-3, 2, 30))
        ),
        "GP": make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(gp_kernel, normalize_y=True, n_restarts_optimizer=5, random_state=config.SEED),
        ),
        "RF": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=config.SEED),
    }


def _fwd(t, y):
    return np.log(y) if t in LOG_TARGETS else y


def _inv(t, y):
    return np.exp(y) if t in LOG_TARGETS else y


def loocv(df: pd.DataFrame) -> pd.DataFrame:
    """LOOCV R2 / MAE (in original units) for every model x response."""
    X = df[FEATURES].values
    rows = []
    for t in TARGETS:
        y = _fwd(t, df[t].values)
        for name, est in candidate_models().items():
            pred = np.empty_like(y)
            for tr, te in LeaveOneOut().split(X):
                m = clone(est).fit(X[tr], y[tr])
                pred[te] = m.predict(X[te])
            yt, yp = _inv(t, y), _inv(t, pred)
            rows.append({
                "target": t, "model": name,
                "loocv_r2": r2_score(yt, yp),
                "loocv_mae": mean_absolute_error(yt, yp),
                "loocv_mape_pct": float(np.mean(np.abs(yp - yt) / yt) * 100),
            })
    return pd.DataFrame(rows)


@dataclass
class QualityModel:
    models: dict            # target -> fitted estimator
    chosen: dict            # target -> model name
    gp_models: dict         # target -> fitted GP (for uncertainty)

    def predict(self, X: pd.DataFrame | np.ndarray, return_std: bool = False):
        Xa = X[FEATURES].values if isinstance(X, pd.DataFrame) else np.asarray(X, float)
        out = {}
        std = {}
        for t, m in self.models.items():
            out[t] = _inv(t, m.predict(Xa))
            if return_std:
                gp = self.gp_models[t]
                # GP sits inside a pipeline: scale X, then ask the final step for std
                Z = gp[:-1].transform(Xa)
                mu, s = gp[-1].predict(Z, return_std=True)
                if t in LOG_TARGETS:
                    std[t] = np.exp(mu) * s       # delta-method approx
                else:
                    std[t] = s
        out = pd.DataFrame(out)
        if return_std:
            return out, pd.DataFrame(std)
        return out

    def save(self, path=None):
        path = path or config.MODELS / "quality_model.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path=None) -> "QualityModel":
        return joblib.load(path or config.MODELS / "quality_model.joblib")


def fit_quality_model(df: pd.DataFrame, cv: pd.DataFrame) -> QualityModel:
    X = df[FEATURES].values
    models, chosen, gps = {}, {}, {}
    cands = candidate_models()
    for t in TARGETS:
        y = _fwd(t, df[t].values)
        best = cv[cv.target == t].sort_values("loocv_mae").iloc[0]["model"]
        chosen[t] = best
        models[t] = clone(cands[best]).fit(X, y)
        gps[t] = clone(cands["GP"]).fit(X, y)
    return QualityModel(models, chosen, gps)


def confirmation_check(qm: QualityModel) -> pd.DataFrame:
    x = pd.DataFrame([PAPER_CONFIRMATION["inputs"]])
    p = qm.predict(x).iloc[0]
    rows = []
    for t in TARGETS:
        m = PAPER_CONFIRMATION["measured"][t]
        rows.append({"target": t, "measured": m, "predicted": float(p[t]),
                     "abs_err_pct": abs(float(p[t]) - m) / m * 100})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Setting optimisation
# ---------------------------------------------------------------------------
def settings_grid(step: dict | None = None) -> pd.DataFrame:
    step = step or {"on_us": 0.5, "off_us": 0.5, "sv_v": 1.0, "wt_n": 0.5}
    axes = [np.arange(lo, hi + 1e-9, step[k]) for k, (lo, hi) in config.PARAM_BOUNDS.items()]
    mesh = np.array(np.meshgrid(*axes, indexing="ij")).reshape(4, -1).T
    return pd.DataFrame(mesh, columns=FEATURES)


def pareto_front(df: pd.DataFrame, minimise: str = "ra_um", maximise: str = "mrr_mm3_s") -> pd.DataFrame:
    d = df.sort_values([minimise, maximise], ascending=[True, False])
    best, keep = -np.inf, []
    for i, r in d.iterrows():
        if r[maximise] > best:
            keep.append(i)
            best = r[maximise]
    return d.loc[keep]


def save_cv_report(cv: pd.DataFrame, conf: pd.DataFrame, qm: QualityModel):
    config.MODELS.mkdir(parents=True, exist_ok=True)
    report = {
        "chosen_models": qm.chosen,
        "loocv": cv.round(4).to_dict(orient="records"),
        "paper_confirmation_run": conf.round(4).to_dict(orient="records"),
    }
    (config.MODELS / "quality_model_report.json").write_text(json.dumps(report, indent=2))
