#!/bin/bash
# Full GPU experiment run on one A100 (Optuna tuning -> benchmark -> wire EDM deep models -> figures).
# Submit from the project folder:   sbatch scripts/sol/run_gpu.sbatch
# Quick version:                    sbatch --export=ALL,TRIALS=8,SEEDS=3 scripts/sol/run_gpu.sbatch
#SBATCH -J wedm-gpu
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-10:00
#SBATCH -o logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=%u@asu.edu

module load mamba/latest
source activate wedm
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export TRIALS="${TRIALS:-20}" SEEDS="${SEEDS:-5}"
echo "Job $SLURM_JOB_ID on $(hostname)  TRIALS=$TRIALS SEEDS=$SEEDS"
bash scripts/run_gpu_experiments.sh
