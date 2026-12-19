"""Optuna hyper-parameter search for the deep RUL models (validation engines only - the
official test set is never used for tuning). Bad trials are pruned after a few epochs
with a median pruner, so a GPU sweep of ~30 trials per model is affordable.
"""
from __future__ import annotations

import json

import numpy as np
import optuna

from . import data as D
from .benchmark import OUT
from .models import build
from .trainer import fit, pick_device, set_seed

BEST_PARAMS = OUT / "best_params.json"


def space(trial: optuna.Trial, model: str) -> tuple[dict, dict]:
    train = {"lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
             "weight_decay": trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True),
             "noise_std": trial.suggest_float("noise_std", 0.0, 0.15),
             "batch": trial.suggest_categorical("batch", [128, 256, 512])}
    drop = trial.suggest_float("dropout", 0.05, 0.4)
    if model == "lstm":
        arch = {"hidden": trial.suggest_categorical("hidden", [32, 64, 96, 128]),
                "layers": trial.suggest_int("layers", 1, 3), "dropout": drop}
    elif model == "tcn":
        arch = {"channels": trial.suggest_categorical("channels", [32, 48, 64, 96]),
                "levels": trial.suggest_int("levels", 3, 5), "kernel": trial.suggest_categorical("kernel", [2, 3, 5]),
                "dropout": drop}
    else:
        d = trial.suggest_categorical("d_model", [32, 64, 96])
        arch = {"d_model": d, "heads": trial.suggest_categorical("heads", [2, 4]),
                "layers": trial.suggest_int("layers", 1, 4), "ff": 2 * d, "dropout": drop}
    return arch, train


def tune(subsets=D.SUBSETS, models=("lstm", "tcn", "transformer"), n_trials=30, epochs=40, device="auto",
         force=False):
    """Studies already in best_params.json are skipped (resume after a time-out) unless force=True."""
    dev = pick_device(device)
    best = json.loads(BEST_PARAMS.read_text()) if BEST_PARAMS.exists() else {}
    OUT.mkdir(parents=True, exist_ok=True)
    for s in subsets:
        P = D.prepare(s)
        X, y, u, _ = D.windows(P.train, P.features)
        fit_u, rest_u = D.split_units(u, 0.30, seed=0)       # same split as the benchmark
        rest = np.array(sorted(rest_u))
        mf, mv = np.isin(u, list(fit_u)), np.isin(u, rest[: len(rest) // 2])
        for m in models:
            if m in best.get(s, {}) and not force:
                print(f"[{s}] {m:12s} already tuned (val RMSE {best[s][m]['val_rmse']:.2f}) - skipping")
                continue

            def objective(trial):
                arch, tr = space(trial, m)
                set_seed(0)
                net = build(m, X.shape[-1], "full", overrides=arch)

                def cb(ep, val):
                    trial.report(val, ep)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                _, hist = fit(net, X[mf], y[mf], X[mv], y[mv], scale=D.RUL_CAP, epochs=epochs,
                              batch=tr["batch"], lr=tr["lr"], weight_decay=tr["weight_decay"],
                              noise_std=tr["noise_std"], patience=10, device=dev, epoch_callback=cb)
                return min(h["val_rmse"] for h in hist)

            study = optuna.create_study(direction="minimize", study_name=f"{s}-{m}",
                                        sampler=optuna.samplers.TPESampler(seed=0),
                                        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))
            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
            arch, tr = space(optuna.trial.FixedTrial(study.best_params), m)
            best.setdefault(s, {})[m] = {"arch": arch, "train": tr, "val_rmse": study.best_value,
                                         "n_trials": len(study.trials)}
            print(f"[{s}] {m:12s} best val RMSE {study.best_value:.2f}  {study.best_params}")
            BEST_PARAMS.write_text(json.dumps(best, indent=2))   # save after every study
    return best


def load_best() -> dict:
    return json.loads(BEST_PARAMS.read_text()) if BEST_PARAMS.exists() else {}
