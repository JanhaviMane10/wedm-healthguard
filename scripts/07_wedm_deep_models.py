"""Step 7 (GPU) - deep multi-task RUL models on the wire EDM fleet vs LightGBM.

  python scripts/07_wedm_deep_models.py --profile smoke            # CPU check (~2 min)
  python scripts/07_wedm_deep_models.py --profile full --seeds 3   # GPU
"""
import argparse, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
from rulbench.wedm_deep import run

ap = argparse.ArgumentParser()
ap.add_argument("--profile", choices=["smoke", "full"], default="smoke")
ap.add_argument("--models", nargs="+", default=["lstm", "tcn", "transformer"])
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--device", default="auto")
a = ap.parse_args()
run(a.models, a.profile, a.epochs, a.seeds, a.device)
