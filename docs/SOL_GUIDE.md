# Running the GPU experiments on ASU Sol

Sol is ASU's supercomputer (Slurm scheduler, NVIDIA A100 GPUs). Three job files are ready in `scripts/sol/`.

## 1. Connect
1. Connect to the ASU Cisco VPN.
2. Open a terminal on Sol: go to **sol.asu.edu**, then **System**, then **Sol Shell Access**. Or run `ssh <asurite>@sol.asu.edu`.

## 2. Get the project onto Sol
After pushing to GitHub (commit plan, Parts A + B):
```bash
git clone https://github.com/<your-username>/wedm-healthguard.git
cd wedm-healthguard
```
(Alternative: upload the zip with the sol.asu.edu **Files** browser and run `unzip wedm-healthguard.zip`.)

## 3. One-time environment setup (about 10-15 min)
Don't install on the login node. Open an interactive session first:
```bash
interactive -p htc -c 4 -t 60
cd ~/wedm-healthguard
bash scripts/sol/setup_env.sh
exit                      # leave the interactive session
```
This creates a mamba env `wedm` (Python 3.13 + PyTorch CUDA 12.6), installs the requirements and downloads
the NASA data.

## 4. Smoke test (15 min, do this first)
```bash
sbatch scripts/sol/smoke_test.sbatch
squeue -u $USER                     # wait until it disappears from the list
cat logs/wedm-smoke-*.out           # must show "CUDA available: True" and test RMSE lines
```

## 5. Full run
```bash
sbatch scripts/sol/run_gpu.sbatch                                  # standard: TRIALS=20, SEEDS=5
# or quicker:
sbatch --export=ALL,TRIALS=8,SEEDS=3 scripts/sol/run_gpu.sbatch
```
* It requests 1 x A100, 8 cores, 32 GB RAM and up to 10 h on the `public` partition / `public` QoS
  (not preempted). Expected runtime is a few hours. You get an email at your ASU address when it ends.
* Watch progress: `tail -f logs/wedm-gpu-<jobid>.out`. Cancel: `scancel <jobid>`.

## 6. Bring results back and commit
Results are written to `results/` and `reports/figures/` on Sol. Either:
* **Through git (easiest):** on Sol, commit and push Part C of the commit plan, then `git pull` on your laptop.
  The first push from Sol needs a GitHub personal access token as the password.
* **Or download:** on Sol, run `zip -r gpu_results.zip results reports/figures README.md` and download it
  with the sol.asu.edu Files browser. Unzip into your local project, then do Part C.

## Troubleshooting
| Problem | Fix |
|---|---|
| `module load cuda-12.6.1...` fails | `module avail cuda`, then edit the module line in `setup_env.sh` and both `.sbatch` files |
| Job stuck in `PD` (pending) a long time | A100s are busy. Try `sbatch -G a30:1 scripts/sol/run_gpu.sbatch` (24 GB is plenty for these models) |
| `Invalid qos` / partition errors | Check `myfairshare` or the RC docs Partition and QoS list. Students in a course may need `-q class` |
| `CUDA available: False` | The job had no GPU (missing `-G`), or torch was installed without CUDA. Rerun the setup script |
| Out of time | Resubmit with `--export=ALL,TRIALS=8,SEEDS=3`. Tuning results already saved in `results/cmapss/best_params.json` are reused |
