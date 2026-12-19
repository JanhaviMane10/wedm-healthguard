"""Deep multi-task RUL for the wire EDM fleet: one sequence model predicts the remaining
life of all four wear parts from the last W logged shifts. Compared head-to-head with the
per-part LightGBM models on the SAME held-out machines.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from wedm import config as WC
from wedm.features import build_features, health_feature_cols, to_model_matrix
from wedm.health_models import LGB_REG, RUL_CAP

from .benchmark import ROOT
from .models import build
from .trainer import fit, pick_device, predict, set_seed

OUT = ROOT / "results" / "wedm_deep"
KEYS = WC.COMPONENT_KEYS
W = 12  # shifts of history (~1 working week)


def _matrix(feat: pd.DataFrame):
    num = [c for c in health_feature_cols() if c not in ("machine_type", "material")]
    X = feat[num].astype(float).copy()
    for c, cats in (("machine_type", list(WC.MACHINES)), ("material", list(WC.MATERIALS))):
        for v in cats:
            X[f"{c}={v}"] = (feat[c] == v).astype(float)
    return X


def sequences(feat, X, mu, sd):
    Xs, Ys, M = [], [], []
    caps = np.array([RUL_CAP[k] for k in KEYS])
    Z = ((X - mu) / sd).fillna(0).values.astype(np.float32)
    Y = feat[[f"rul_{k}" for k in KEYS]].values.astype(np.float32)
    Y = np.minimum(Y, caps) / caps                         # per-part scaling to ~[0, 1]; NaN stays NaN
    for m, idx in feat.groupby("machine_id").indices.items():
        z, y = Z[idx], Y[idx]
        for e in range(W, len(idx) + 1):
            Xs.append(z[e - W:e])
            Ys.append(y[e - 1])
            M.append(m)
    return np.stack(Xs), np.stack(Ys), np.array(M)


def split_machines(machines, seed=0):
    rng = np.random.default_rng(seed)
    test, val = [], []
    for t in WC.MACHINES:
        ms = sorted(m for m in machines if m.startswith(t.split()[-1]))
        rng.shuffle(ms)
        test += ms[:2]
        val += ms[2:3]
    train = [m for m in machines if m not in test + val]
    return train, val, test


def run(models=("lstm", "tcn", "transformer"), profile="smoke", epochs=None, seeds=1, device="auto"):
    dev = pick_device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(WC.DATA_SIM / "fleet_shift_logs.csv.gz")
    feat = build_features(df)
    feat = feat[feat.cut_hours > 0].sort_values(["machine_id", "day", "shift"]).reset_index(drop=True)
    tr_m, va_m, te_m = split_machines(sorted(feat.machine_id.unique()))
    X = _matrix(feat)
    mu, sd = X[feat.machine_id.isin(tr_m)].mean(), X[feat.machine_id.isin(tr_m)].std().replace(0, 1)
    Xs, Ys, M = sequences(feat, X, mu, sd)
    caps = np.array([RUL_CAP[k] for k in KEYS])
    a, b, c = (np.isin(M, s) for s in (tr_m, va_m, te_m))
    print(f"Wire EDM fleet: {len(Xs)} sequences of {W} shifts | machines train/val/test = "
          f"{len(tr_m)}/{len(va_m)}/{len(te_m)} | device {dev}")
    rows = []

    # LightGBM per part, same machines (current-shift row features, as in the main project)
    t0 = time.time()
    mask_rows = feat.machine_id.isin(tr_m).values
    test_rows = feat.machine_id.isin(te_m).values
    Xt = to_model_matrix(feat[health_feature_cols()])
    lgb_pred = {}
    for k in KEYS:
        ok = mask_rows & feat[f"rul_{k}"].notna().values
        m = lgb.LGBMRegressor(**LGB_REG).fit(Xt[ok], feat.loc[ok, f"rul_{k}"].clip(upper=RUL_CAP[k]))
        lgb_pred[k] = np.clip(m.predict(Xt[test_rows]), 0, RUL_CAP[k])
    tf = feat[test_rows]
    for k in KEYS:
        ok = tf[f"rul_{k}"].notna().values
        y = tf[f"rul_{k}"].clip(upper=RUL_CAP[k]).values[ok]
        rows.append({"model": "lightgbm (per part)", "component": k,
                     "MAE_h": float(np.mean(np.abs(lgb_pred[k][ok] - y))), "train_sec": time.time() - t0})

    ep = epochs or (5 if profile == "smoke" else 80)
    for name in models:
        preds = []
        t0 = time.time()
        for seed in range(seeds):
            set_seed(seed)
            net = build(name, Xs.shape[-1], profile, out_dim=len(KEYS))
            net, hist = fit(net, Xs[a], Ys[a], Xs[b], Ys[b], scale=1.0, epochs=ep,
                            lr=2e-3 if profile == "smoke" else 1e-3, patience=12, noise_std=0.02, device=dev)
            preds.append(predict(net, Xs[c], 1.0))
        P = np.clip(np.mean(preds, axis=0), 0, None) * caps
        Yt = Ys[c] * caps
        for j, k in enumerate(KEYS):
            ok = ~np.isnan(Yt[:, j])
            rows.append({"model": f"{name} (multi-task)", "component": k,
                         "MAE_h": float(np.mean(np.abs(P[ok, j] - Yt[ok, j]))),
                         "train_sec": (time.time() - t0) / seeds})
        print(f"  {name:12s} done in {time.time() - t0:.0f}s")
    res = pd.DataFrame(rows)
    piv = res.pivot(index="component", columns="model", values="MAE_h").round(2)
    res.to_csv(OUT / "results.csv", index=False)
    piv.to_csv(OUT / "mae_by_component.csv")
    print("\nTest MAE (cutting hours) on held-out machines:\n", piv.to_string())
    return res
