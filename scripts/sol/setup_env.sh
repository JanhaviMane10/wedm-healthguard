#!/usr/bin/env bash
# One-time setup on ASU Sol. Run INSIDE an interactive session (not on the login node):
#   interactive -p htc -c 4 -t 60
#   bash scripts/sol/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

module load mamba/latest
# a CUDA module is recommended by Research Computing for GPU packages; list options with: module avail cuda
module load cuda-12.6.1-gcc-12.1.0 || echo "CUDA module name changed - run 'module avail cuda' and edit this line"

if ! mamba env list | grep -q "^wedm "; then
  mamba create -y -n wedm -c conda-forge python=3.13
fi
source activate wedm

# pip is allowed inside an activated mamba env (RC guidance)
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-train.txt

# download + verify NASA C-MAPSS now, so the GPU job doesn't depend on compute-node internet access
python -c "import sys; sys.path.insert(0, 'src'); from rulbench.data import download; download()"
python -c "import torch; print('torch', torch.__version__, 'built for CUDA', torch.version.cuda)"
echo "Setup done. Next: sbatch scripts/sol/smoke_test.sbatch"
