#!/usr/bin/env bash
# Runs every GPU experiment in order and logs to results/gpu_run_log.txt
#   bash scripts/run_gpu_experiments.sh            # standard  (TRIALS=20, SEEDS=5)
#   TRIALS=8 SEEDS=3 bash scripts/run_gpu_experiments.sh   # quick version
set -euo pipefail
cd "$(dirname "$0")/.."
TRIALS="${TRIALS:-20}"
SEEDS="${SEEDS:-5}"
EP=()                       # optional EPOCHS=... override (used only for quick testing)
if [ -n "${EPOCHS:-}" ]; then EP=(--epochs "$EPOCHS"); fi
mkdir -p results
LOG=results/gpu_run_log.txt
{
  echo "=== WEDM-HealthGuard GPU run  $(date)  TRIALS=$TRIALS SEEDS=$SEEDS ==="
  nvidia-smi --query-gpu=name,memory.total --format=csv || echo "nvidia-smi not found"
  python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

  echo -e "\n>>> [1/4] Optuna hyper-parameter search"
  python scripts/06_tune_hyperparams.py --trials "$TRIALS" "${EP[@]}"

  echo -e "\n>>> [2/4] C-MAPSS benchmark (tuned models, $SEEDS seeds)"
  python scripts/05_cmapss_benchmark.py --profile full --seeds "$SEEDS" "${EP[@]}"

  echo -e "\n>>> [3/4] Deep multi-task models on the wire EDM fleet"
  python scripts/07_wedm_deep_models.py --profile full --seeds 3 "${EP[@]}"

  echo -e "\n>>> [4/4] Figures"
  python scripts/08_benchmark_figures.py
  echo -e "\n=== finished $(date) ==="
} 2>&1 | tee "$LOG"
