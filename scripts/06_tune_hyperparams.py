"""Step 6 (GPU) - Optuna search for LSTM / TCN / Transformer hyper-parameters.

  python scripts/06_tune_hyperparams.py --trials 30            # GPU, all subsets (~1-3 h)
  python scripts/06_tune_hyperparams.py --trials 2 --epochs 3 --subsets FD001   # CPU smoke test
Results -> results/cmapss/best_params.json, picked up automatically by
`05_cmapss_benchmark.py --profile full`.
"""
import argparse, os, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from rulbench import data as D
from rulbench.tune import tune

ap = argparse.ArgumentParser()
ap.add_argument("--subsets", nargs="+", default=D.SUBSETS)
ap.add_argument("--models", nargs="+", default=["lstm", "tcn", "transformer"])
ap.add_argument("--trials", type=int, default=30)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--device", default="auto")
ap.add_argument("--force", action="store_true", help="re-tune studies already in best_params.json")
a = ap.parse_args()
D.download()
tune(a.subsets, a.models, a.trials, a.epochs, a.device, a.force)
