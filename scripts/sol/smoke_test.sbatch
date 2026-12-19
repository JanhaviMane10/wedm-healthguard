#!/bin/bash
# 15-minute check that the GPU, PyTorch and data all work before the long run.
#SBATCH -J wedm-smoke
#SBATCH -p htc
#SBATCH -q public
#SBATCH -G 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 15
#SBATCH -o logs/%x-%j.out
#SBATCH --export=NONE

module load mamba/latest
source activate wedm
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
nvidia-smi
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python scripts/05_cmapss_benchmark.py --profile smoke --subsets FD001 --models lstm transformer --no-mlflow --out-dir /tmp/wedm_smoke_$SLURM_JOB_ID
