# GPU run guide

Everything in this repo has been tested end to end on CPU with small "smoke" settings. The
**final** deep-learning numbers come from one GPU run, which you do once.

## What the GPU run does
| Step | Script | What it produces |
|---|---|---|
| 1 | `06_tune_hyperparams.py` | Optuna search (validation engines only) for LSTM, TCN and Transformer on FD001-FD004 -> `results/cmapss/best_params.json` |
| 2 | `05_cmapss_benchmark.py --profile full` | Tuned models x 5 seeds + LightGBM, ensembles, conformal 90% intervals -> `results/cmapss/*` |
| 3 | `07_wedm_deep_models.py --profile full` | Multi-task LSTM/TCN/Transformer on the wire EDM fleet vs LightGBM -> `results/wedm_deep/*` |
| 4 | `08_benchmark_figures.py` | Figures 09-12 in `reports/figures/` |

All four run with one command: `bash scripts/run_gpu_experiments.sh` (log saved to `results/gpu_run_log.txt`).

## Time
Rough guide for a single modern GPU (T4 / RTX 3060 class or better). Actual time depends on the card
and how many Optuna trials get pruned early.

| Setting | Command | Approx. time |
|---|---|---|
| Quick | `TRIALS=8 SEEDS=3 bash scripts/run_gpu_experiments.sh` | about 1-1.5 h |
| Standard (recommended) | `bash scripts/run_gpu_experiments.sh` | about 2.5-4 h |

## Option 0: ASU Sol supercomputer (A100) - recommended for ASU students
Step-by-step in [SOL_GUIDE.md](SOL_GUIDE.md): `bash scripts/sol/setup_env.sh` once, then `sbatch scripts/sol/run_gpu.sbatch`.

## Option A: Google Colab (free T4)
1. Push the repo to GitHub first (commit plan).
2. Open `notebooks/colab_gpu_runner.ipynb` in Colab (File, Upload notebook, or open it from GitHub).
3. Runtime -> Change runtime type -> **T4 GPU**. Edit `REPO` in the first cell. Run all.
4. A `gpu_results.zip` downloads at the end. Unzip it **into your local project folder** (it overwrites
   `results/` and `reports/figures/`), check the app locally, then commit.
   Free Colab can disconnect after a few hours. If that's a risk, use the quick setting.

## Option B: your own NVIDIA GPU (Windows / Linux)
```bash
# 1. install PyTorch with CUDA - pick the command for your CUDA version at https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu124
# 2. the rest
pip install -r requirements-train.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # must print True
# 3. run (Linux / macOS / Git Bash on Windows)
bash scripts/run_gpu_experiments.sh
```
On plain Windows PowerShell without bash, run the four Python commands from the table above in order:
```powershell
python scripts/06_tune_hyperparams.py --trials 20
python scripts/05_cmapss_benchmark.py --profile full --seeds 5
python scripts/07_wedm_deep_models.py --profile full --seeds 3
python scripts/08_benchmark_figures.py
```

## What to check afterwards
* `results/cmapss/run_meta.json` says `"profile": "full"` and `"device": "cuda"`.
* The app's benchmark tab no longer shows the "SMOKE-TEST results" warning.
* Look at `results/cmapss/summary.csv`. Typical well-tuned values in the literature are RMSE about 11-13 (FD001/FD003)
  and 13-20 (FD002/FD004). Whatever you get, report it honestly, including when LightGBM wins.
* Optional: `mlflow ui --backend-store-uri sqlite:///mlflow.db` and take a screenshot of the run comparison
  for the README.

## If something goes wrong
* `CUDA available: False`: PyTorch was installed without CUDA. Reinstall with the command from pytorch.org.
* Out of memory: run with `--models lstm tcn` first, or lower batch sizes in `src/rulbench/tune.py`.
* Data download fails: download `CMAPSSData.zip` from NASA's Prognostics Data Repository and put the 12
  `.txt` files in `data/cmapss/`. They are checksum-verified.
