# WEDM-HealthGuard

**Predictive maintenance for wire EDM machines: remaining-life prediction, explainable wear drivers,
uncertainty-aware deep learning, and a deployed decision dashboard.**

Built during my internship at **Ruturaj Wirecut, Kolhapur, India** (Mitsubishi MV1200S / MV2400S, Fanuc Robocut),
then benchmarked on **NASA's real C-MAPSS run-to-failure data** against published research.

![Python](https://img.shields.io/badge/Python-3.13-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-GPU-ee4c2c)
![LightGBM](https://img.shields.io/badge/LightGBM-SHAP-green) ![Streamlit](https://img.shields.io/badge/Streamlit-app-ff4b4b)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194e2) ![Optuna](https://img.shields.io/badge/Optuna-tuning-6a4ce2)
![Docker](https://img.shields.io/badge/Docker-ready-2496ed)

**Live demo:** https://wedm-healthguard.streamlit.app/ · **One-page summary:** [docs/EXECUTIVE_SUMMARY.md](docs/EXECUTIVE_SUMMARY.md)

---

## The problem
A wire EDM stops when a wear part gives out: power-feed contacts, the dielectric filter, the deionizer
resin or the diamond wire guides. Shops replace them on fixed intervals or after a failure. A surprise
failure in the middle of a long die job costs machine hours, scrap risk and delivery dates.

## What it does
| Question | Answer in the app |
|---|---|
| How much life is left? | Remaining cutting hours per wear part, plus a health index |
| Why? | SHAP drivers per prediction (spark energy, aluminium on the filter, water temperature...) |
| What should we do? | Prioritised actions with ₹ cost of failing vs planning; parts bundled into one stop; LLM-written shift-handover note |
| Is this job safe to run? | Predicted Ra, kerf, cutting time and wire-break risk, plus safer settings that keep Ra within target |
| Can we trust the numbers? | Calibrated 90% prediction intervals (conformal), held-out-machine validation, real-data benchmark |

## Results

**Wire EDM fleet (held-out machines)**

| Wear part | Model error | Fixed-interval rule | Failures caught early |
|---|---|---|---|
| Power-feed contacts | **±7 h** | ±21 h | 80% |
| Dielectric filter | **±28 h** | ±175 h | 98% |
| DI resin | **±34 h** | ±144 h | 100% |
| Diamond guides | **±106 h** | ±353 h | 100% |

D2 cut-quality model (16 real experiments, leave-one-out): Ra R² 0.99, MRR R² 0.99.

**NASA C-MAPSS benchmark: test RMSE in cycles (lower is better)**

<!-- CMAPSS_RESULTS_START -->
| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| LightGBM | **12.31 ± 0.16** | 14.16 ± 0.09 | **13.35 ± 0.16** | **15.40 ± 0.15** |
| LSTM | 13.97 ± 0.44 | 14.57 ± 0.26 | 13.99 ± 0.28 | 16.20 ± 0.40 |
| TCN | 13.84 ± 0.73 | 14.64 ± 0.63 | 14.60 ± 0.63 | 17.12 ± 0.51 |
| Transformer | 15.36 ± 0.33 | 17.18 ± 0.38 | 18.86 ± 1.15 | 19.08 ± 1.03 |
| Deep ensemble | 13.01 | 13.99 | 13.97 | 16.15 |
| Blend (all) | 12.37 | **13.69** | 13.49 | 15.60 |
| *Published: Bi-LSTM* | *17.60* | *29.67* | *17.62* | *31.84* |
| *Published: CNN-LSTM* | *14.40* | *27.23* | *14.32* | *26.69* |
| *Published: LSTM* | *13.07* | *21.04* | *13.29* | *21.33* |
| *Published: TCN/attention SOTA (survey)* | *11.02* | *13.25* | *11.06* | *18.26* |

Run: `full` profile on `cuda`, 5 seed(s). 90% conformal interval coverage on test: FD001 93%, FD002 91%, FD003 93%, FD004 89%.
<!-- CMAPSS_RESULTS_END -->

![Benchmark](reports/figures/09_cmapss_rmse_comparison.png)
![Conformal intervals](reports/figures/10_cmapss_conformal_intervals.png)

## How it works
```mermaid
flowchart LR
    A[Afridi et al. 2025<br/>16 real D2 experiments] --> B[Cut-quality model<br/>GP / RF, LOOCV]
    B -->|power, MRR per setting| C[Wire EDM fleet simulator<br/>24 machines x 2 years<br/>grounded in maintenance literature]
    C --> D[Feature engineering<br/>rolling trends, energy since change]
    D --> E[LightGBM RUL + wire-break risk<br/>GroupKFold by machine]
    D --> F[PyTorch LSTM / TCN / Transformer<br/>multi-task, GPU]
    E --> G[SHAP + recommendation engine<br/>₹ cost, bundling, safer settings]
    G --> H[Streamlit dashboard<br/>+ LLM handover note]
    N[NASA C-MAPSS<br/>real run-to-failure data] --> O[Optuna tuning on GPU] --> P[Benchmark vs published results<br/>+ conformal 90% intervals]
    P --> H
```

**Key design decisions**
* **Honest validation.** Every fleet score is on machines never seen in training. C-MAPSS models are tuned on
  validation engines only and scored once on the official test sets.
* **Strong baseline first.** A tuned LightGBM on window features is a strong baseline. Deep models have to beat it
  to justify their cost, and the benchmark reports whichever wins.
* **Uncertainty, not just point estimates.** Mondrian split-conformal intervals (Javanmardi & Hüllermeier, 2023)
  are tighter near failure, where decisions are made.
* **Physics in the loop.** Wear in the simulator is driven by discharge power and removal rate from the real
  D2 model, so setting changes affect machine life in a realistic direction.

## Quick start
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py           # trained models are included, so it opens instantly
```
Rebuild or retrain:
```bash
pip install -r requirements-train.txt
python run_pipeline.py                       # classical pipeline, ~2 min CPU
bash scripts/run_gpu_experiments.sh          # deep-learning benchmark on GPU, see docs/GPU_RUN_GUIDE.md
sbatch scripts/sol/run_gpu.sbatch            # same, as a Slurm job on ASU Sol (docs/SOL_GUIDE.md)
pytest -q
```
Docker: `docker build -t wedm-healthguard . && docker run -p 8501:8501 wedm-healthguard`

## Deploy the live demo (free)
1. Push to GitHub. 2. Go to share.streamlit.io, then **New app**, pick this repo and `app/streamlit_app.py`; under **Advanced settings** choose Python 3.13.
3. Optional: under **Secrets**, add `ANTHROPIC_API_KEY = "..."` for LLM-written handover notes (without it, a template note is used).

## Repository map
```
app/                  Streamlit dashboard
src/wedm/             wire EDM: config, quality model, simulator, features, health models, recommendations, copilot
src/rulbench/         deep learning: C-MAPSS data, PyTorch models, trainer, Optuna tuning, conformal, benchmark
scripts/              01-04 classical pipeline · 05-08 deep-learning benchmark · run_gpu_experiments.sh · sol/ (Slurm jobs)
notebooks/            executed walkthrough · Colab GPU runner
results/, reports/    benchmark outputs and figures
docs/                 methodology, model card, executive summary, data dictionary, GPU guide
templates/            shift-log template for real shop data
tests/                pytest (12 tests: leakage, causality, conformal coverage, protocol checks)
.github/workflows/    CI: rebuild pipeline + smoke-train + tests on every push
```

## Data and references
* Afridi et al. (2025), *Investigating WEDM parameters for improved machining of D2 steel*, Int. J. Precision Eng. & Manuf., doi:10.1007/s12541-024-01203-4
* Saxena et al. (2008), *Damage propagation modeling for aircraft engine run-to-failure simulation* (NASA C-MAPSS)
* Javanmardi & Hüllermeier (2023), *Conformal prediction intervals for remaining useful lifetime estimation*, IJPHM
* Abhilash & Chakradhar (IIT Palakkad), wire-breakage prediction in WEDM
* Maintenance intervals: Modern Machine Shop, WSM Technology, EDMZap. Full list in [docs/METHODOLOGY.md](docs/METHODOLOGY.md)

## Limitations
Wire EDM machine-life results use a literature-grounded simulator, because no public wire EDM wear dataset
exists. The shift-log template and retraining path exist so the shop can replace it with real data.
See the [model card](docs/MODEL_CARD.md).

**Author:** Janhavi · Internship at Ruturaj Wirecut, Kolhapur
