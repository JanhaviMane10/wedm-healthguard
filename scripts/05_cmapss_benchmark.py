"""Step 5 - NASA C-MAPSS deep-learning benchmark (GPU recommended for --profile full).

Examples
  python scripts/05_cmapss_benchmark.py --profile smoke --subsets FD001          # 2-min CPU check
  python scripts/05_cmapss_benchmark.py --profile full                            # GPU: all subsets, 5 seeds
  python scripts/05_cmapss_benchmark.py --profile full --subsets FD001 FD003 --models lstm transformer
"""
import argparse, os, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

from rulbench import data as D
from rulbench.benchmark import run

ap = argparse.ArgumentParser()
ap.add_argument("--profile", choices=["smoke", "full"], default="smoke")
ap.add_argument("--subsets", nargs="+", default=D.SUBSETS)
ap.add_argument("--models", nargs="+", default=["lgbm", "lstm", "tcn", "transformer"])
ap.add_argument("--seeds", type=int, default=None)
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--device", default="auto", help="auto | cuda | cpu | mps")
ap.add_argument("--no-mlflow", action="store_true")
ap.add_argument("--verbose", action="store_true", help="print every epoch")
ap.add_argument("--out-dir", default=None, help="where to write results (default results/cmapss)")
a = ap.parse_args()

D.download()
from rulbench.benchmark import OUT
run(a.subsets, a.models, a.profile, a.seeds, a.epochs, a.device, not a.no_mlflow,
    out_dir=Path(a.out_dir) if a.out_dir else OUT, verbose=a.verbose)
