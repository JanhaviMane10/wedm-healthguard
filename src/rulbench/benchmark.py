"""C-MAPSS benchmark: LightGBM vs LSTM vs TCN vs Transformer (+ deep ensemble, conformal intervals).

Every model sees identical data splits:
  train engines -> 70% fit / 15% validation (early stopping) / 15% calibration (conformal)
  official test engines -> final score (last window per engine), never touched before.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import data as D
from .conformal import MondrianConformal, coverage
from .models import build, n_params
from .trainer import fit, pick_device, predict, set_seed

ROOT = D.ROOT
OUT = ROOT / "results" / "cmapss"

# Published reference results (RMSE on the official test sets) - for context, not re-run here.
LITERATURE = [
    {"method": "Bi-LSTM", "FD001": 17.60, "FD002": 29.67, "FD003": 17.62, "FD004": 31.84,
     "source": "arXiv:2511.19124 (Table I)"},
    {"method": "CNN-LSTM", "FD001": 14.40, "FD002": 27.23, "FD003": 14.32, "FD004": 26.69,
     "source": "arXiv:2007.09868 (Table III)"},
    {"method": "LSTM", "FD001": 13.07, "FD002": 21.04, "FD003": 13.29, "FD004": 21.33,
     "source": "Transformer-based fusion models, IEEE Access (2023)"},
    {"method": "TCN/attention SOTA (survey)", "FD001": 11.02, "FD002": 13.25, "FD003": 11.06, "FD004": 18.26,
     "source": "ACM survey doi:10.1145/3838323.3838355"},
]

PROFILES = {
    "smoke": dict(epochs=4, batch=256, lr=2e-3, patience=3, seeds=1),
    "full": dict(epochs=80, batch=256, lr=1e-3, patience=12, seeds=5),
}


# ------------------------------------------------------------------ tabular baseline
def window_features(X: np.ndarray) -> np.ndarray:
    """last, mean, std, slope of every channel over the window -> [n, 4F]."""
    t = np.arange(X.shape[1], dtype=np.float32)
    t = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
    slope = np.einsum("ntf,t->nf", X, t)
    return np.concatenate([X[:, -1], X.mean(1), X.std(1), slope], axis=1)


def fit_lgbm(Xtr, ytr, Xva, yva, seed):
    m = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                          random_state=seed, verbose=-1)
    m.fit(window_features(Xtr), ytr, eval_set=[(window_features(Xva), yva)],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


# ------------------------------------------------------------------ runner
def run(subsets=D.SUBSETS, models=("lgbm", "lstm", "tcn", "transformer"), profile="smoke", seeds=None,
        epochs=None, device="auto", use_mlflow=True, out_dir: Path = OUT, verbose=False):
    cfg = dict(PROFILES[profile])
    if seeds is not None:
        cfg["seeds"] = seeds
    if epochs is not None:
        cfg["epochs"] = epochs
    dev = pick_device(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    mlf = _mlflow(use_mlflow)
    tuned = _load_tuned() if profile == "full" else {}
    if tuned:
        print(f"Using Optuna-tuned hyper-parameters from {out_dir / 'best_params.json'}")
    print(f"Device: {dev}  | profile: {profile}  | {cfg}")
    runs, preds_store = [], {}
    for s in subsets:
        P = D.prepare(s)
        Xall, yall, uall, _ = D.windows(P.train, P.features)
        fit_u, rest_u = D.split_units(uall, 0.30, seed=0)
        rest = np.array(sorted(rest_u))
        val_u, cal_u = set(rest[: len(rest) // 2]), set(rest[len(rest) // 2:])
        mf, mv, mc = (np.isin(uall, list(x)) for x in (fit_u, val_u, cal_u))
        Xte, yte, ute, _ = D.windows(P.test, P.features, last_only=True)
        Xtraj, ytraj, utraj, ctraj = D.windows(P.test, P.features)
        print(f"\n[{s}] windows fit/val/cal = {mf.sum()}/{mv.sum()}/{mc.sum()}  test engines = {len(yte)}")
        store = {"cal": [], "test": [], "traj": []}
        for mname in models:
            for seed in range(cfg["seeds"]):
                set_seed(seed)
                t0 = time.time()
                if mname == "lgbm":
                    m = fit_lgbm(Xall[mf], yall[mf], Xall[mv], yall[mv], seed)
                    pr = lambda X: m.predict(window_features(X))  # noqa: E731
                    extra = {"n_params": int(m.booster_.num_trees()), "epochs": int(m.best_iteration_ or 0)}
                    val_rmse = D.rmse(yall[mv], pr(Xall[mv]))
                else:
                    tp = tuned.get(s, {}).get(mname, {})
                    tr = {"batch": cfg["batch"], "lr": cfg["lr"], **tp.get("train", {})}
                    net = build(mname, Xall.shape[-1], "smoke" if profile == "smoke" else "full",
                                overrides=tp.get("arch"))
                    net, hist = fit(net, Xall[mf], yall[mf], Xall[mv], yall[mv], scale=D.RUL_CAP,
                                    epochs=cfg["epochs"], patience=cfg["patience"], device=dev,
                                    verbose=verbose, **tr)
                    pr = lambda X, net=net: predict(net, X, D.RUL_CAP)  # noqa: E731
                    extra = {"n_params": n_params(net), "epochs": len(hist)}
                    val_rmse = min(h["val_rmse"] for h in hist)
                p_te = np.clip(pr(Xte), 0, D.RUL_CAP)
                p_cal = np.clip(pr(Xall[mc]), 0, D.RUL_CAP)
                p_traj = np.clip(pr(Xtraj), 0, D.RUL_CAP)
                r = {"subset": s, "model": mname, "seed": seed, "test_rmse": D.rmse(yte, p_te),
                     "test_score": D.nasa_score(yte, p_te), "val_rmse": val_rmse,
                     "train_sec": time.time() - t0, **extra}
                runs.append(r)
                print(f"  {mname:12s} seed {seed}: test RMSE {r['test_rmse']:6.2f}  score {r['test_score']:9.1f}"
                      f"  ({r['train_sec']:.0f}s, {extra['epochs']} ep)")
                if mlf:
                    with mlf.start_run(run_name=f"{s}-{mname}-s{seed}"):
                        mlf.log_params({"subset": s, "model": mname, "seed": seed, "profile": profile,
                                        "window": D.WINDOW, "rul_cap": D.RUL_CAP, **{k: v for k, v in cfg.items()
                                                                                     if k != "seeds"}})
                        mlf.log_metrics({k: float(v) for k, v in r.items() if k not in
                                         ("subset", "model", "seed")})
                store["cal"].append((mname, p_cal))
                store["test"].append((mname, p_te))
                store["traj"].append((mname, p_traj))
        # ---- ensembles: average seeds within a model, then average models (equal weights)
        names = sorted(set(n for n, _ in store["test"]))
        per_model = {k: {n: np.mean([p for nn, p in store[k] if nn == n], axis=0) for n in names}
                     for k in ("test", "cal", "traj")}
        combos = {"deep_ensemble": [n for n in names if n != "lgbm"], "blend_all": names}
        final = None
        for cname, members in combos.items():
            if len(members) < 2 and cname == "blend_all" or not members:
                continue
            pe, pc, pt = (np.mean([per_model[k][n] for n in members], axis=0) for k in ("test", "cal", "traj"))
            cp = MondrianConformal(alpha=0.10).fit(yall[mc], pc)
            lo, hi = cp.interval(pe)
            r = {"subset": s, "model": cname, "seed": -1, "test_rmse": D.rmse(yte, pe),
                 "test_score": D.nasa_score(yte, pe), "val_rmse": np.nan, "train_sec": 0.0,
                 "n_params": np.nan, "epochs": np.nan, "pi90_coverage": coverage(yte, lo, hi),
                 "pi90_mean_width": float(np.mean(hi - lo))}
            runs.append(r)
            print(f"  {cname:12s}        : test RMSE {r['test_rmse']:6.2f}  score {r['test_score']:9.1f}"
                  f"  | 90% interval coverage {r['pi90_coverage']:.2f}, mean width {r['pi90_mean_width']:.1f}")
            final = (cname, pe, pc, pt, cp, lo, hi)
        if final:
            cname, pe, pc, pt, cp, lo, hi = final
            tlo, thi = cp.interval(pt)
            traj = pd.DataFrame({"unit": utraj, "cycle": ctraj, "y_true": ytraj, "pred": pt, "lo90": tlo,
                                 "hi90": thi})
            last = pd.DataFrame({"unit": ute, "y_true": yte, "pred": pe, "lo90": lo, "hi90": hi})
            for n_ in names:
                traj[f"pred_{n_}"] = per_model["traj"][n_]
                last[f"pred_{n_}"] = per_model["test"][n_]
            traj.round(3).to_csv(out_dir / f"test_trajectories_{s}.csv.gz", index=False)
            last.round(3).to_csv(out_dir / f"test_last_{s}.csv", index=False)
            json.dump({"final_model": cname, "alpha": 0.1, "q_by_bin": cp.q, "bins": [0, 40, 80, "inf"]},
                      open(out_dir / f"conformal_{s}.json", "w"), indent=2)
    df = pd.DataFrame(runs)
    df.to_csv(out_dir / "runs.csv", index=False)
    summ = summarise(df)
    summ.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(LITERATURE).to_csv(out_dir / "literature.csv", index=False)
    (out_dir / "run_meta.json").write_text(json.dumps({"profile": profile, "device": str(dev), **cfg,
                                                       "models": list(models), "subsets": list(subsets)}, indent=2))
    print("\nSummary (mean ± std over seeds):\n", summ.to_string(index=False))
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["subset", "model"])
    s = g.agg(rmse_mean=("test_rmse", "mean"), rmse_std=("test_rmse", "std"), score_mean=("test_score", "mean"),
              score_std=("test_score", "std"), runs=("seed", "count"), train_sec=("train_sec", "mean")).reset_index()
    if "pi90_coverage" in df:
        cov = df.dropna(subset=["pi90_coverage"]).set_index(["subset", "model"])[["pi90_coverage", "pi90_mean_width"]]
        s = s.join(cov, on=["subset", "model"])
    return s.round(3)


def _load_tuned():
    from .tune import load_best
    return load_best()


def _mlflow(enabled):
    if not enabled:
        return None
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed - skipping experiment tracking")
        return None
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("cmapss-rul-benchmark")
    return mlflow
