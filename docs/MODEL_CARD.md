# Model card

| | |
|---|---|
| **Models** | (1) D2 cut-quality: Gaussian process / random forest. (2) Wear-part RUL: LightGBM per part. (3) Wire-break risk: LightGBM classifier. (4) Benchmark: LSTM, TCN, Transformer (PyTorch), LightGBM, ensembles with split-conformal intervals |
| **Intended use** | Decision support for maintenance planning and job set-up on wire EDM machines. A human decides. |
| **Not for** | Safety-critical decisions or automatic machine control. Do not use on materials or settings outside the trained ranges without recalibration. |
| **Training data** | Afridi et al. 2025 D2 experiments (16 real runs); 35,040 simulated shift logs (24 machines, 2 years); NASA C-MAPSS FD001-FD004 (real benchmark) |
| **Evaluation** | Leave-one-out (16 runs); GroupKFold by machine (fleet); official C-MAPSS test sets, last cycle, RUL capped at 125 |
| **Uncertainty** | GP 95% band for cut quality; Mondrian split-conformal 90% intervals for C-MAPSS RUL, with empirical coverage reported |
| **Known limitations** | Fleet models are trained on simulated data. Cut-quality model is from one study and one material, with other materials scaled by assumed factors. Controller setting codes on Mitsubishi and Fanuc machines need mapping to µs/V/N. |
| **Fairness / privacy** | No personal data. Shop logs contain machine data only. |
| **Maintenance** | Retrain quarterly on real shop logs (`scripts/03_train_health_models.py`); recalibrate the quality model with 4-6 test cuts per machine. |
