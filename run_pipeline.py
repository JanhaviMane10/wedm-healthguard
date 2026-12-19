"""Rebuild everything from scratch: quality model -> fleet simulation -> health models -> figures.

    python run_pipeline.py          (~2 minutes on a laptop CPU, no GPU needed)
"""
import subprocess
import sys
import time
from pathlib import Path

STEPS = ["01_train_quality_model.py", "02_simulate_fleet.py", "03_train_health_models.py", "04_make_figures.py"]
root = Path(__file__).resolve().parent
t0 = time.time()
for s in STEPS:
    print(f"\n{'=' * 70}\n>>> {s}\n{'=' * 70}", flush=True)
    r = subprocess.run([sys.executable, str(root / "scripts" / s)], cwd=root)
    if r.returncode:
        sys.exit(f"Step {s} failed")
print(f"\nPipeline finished in {time.time() - t0:.0f}s. Launch the app with:  streamlit run app/streamlit_app.py")
