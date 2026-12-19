# Methodology

## 1. Problem

Ruturaj Wirecut (Shiroli MIDC, Kolhapur) runs wire EDM machines (Mitsubishi MV1200S, Mitsubishi MV2400S,
Fanuc Robocut) for press tools, jigs & fixtures and precision parts. Two questions matter on the shop floor:

1. **How much life is left in the machine's wear parts, what is wearing them, and what should we do?**
2. **Which settings give the surface finish we need without breaking wire or wasting time?**

No public dataset records wire EDM machine wear over time, and the shop does not yet log machine data.
The project therefore combines **real published process data** with a **literature-grounded simulator**,
and ships a **logging template** so the models can be retrained on the shop's own data.

## 2. Data

### 2.1 Real data - D2 cut quality (`data/raw/afridi2025_d2_wedm.csv`)

Afridi, S.A., Younas, M., Khan, Z., Khan, A.M. (2025). *Investigating wire electric-discharge machining (WEDM)
parameters for improved machining of D2 steel: a multi-objective optimization study.* International Journal of
Precision Engineering and Manufacturing. doi:10.1007/s12541-024-01203-4 (open access).

* AISI D2 tool steel, 8 mm thick, 0.25 mm wire, submerged-type machine (closest public match to a die shop).
* Taguchi L16: ON 2-14 µs, OFF 10-16 µs, SV 35-50 V, WT 9-12 N, each run repeated twice and averaged.
* Responses: Ra (µm), kerf (µm), power (W), MRR (mm³/s).

**Data-quality note.** The paper's RSM "optimised" confirmation run (ON 5.5, OFF 10, SV 50, WT 9; reported
MRR 0.0125 mm³/s, Ra 1.126 µm) is inconsistent with its own Table 5, where every ON = 6 µs run has
MRR 0.075-0.137 mm³/s and Ra about 2.4-2.6 µm. All of our models (and simple interpolation) predict Ra about 2.3 µm and
MRR about 0.09 at that point. We report this discrepancy and do **not** use that run as validation.

### 2.2 Simulated data - fleet shift logs (`data/simulated/`, generated)

24 virtual machines (8 per model type) x 730 days x 2 shifts = 35,040 shift records. Each record holds only
what an operator can log: job (material, thickness, taper), settings, cutting hours, water temperature and
conductivity, filter pressure drop, cutting speed vs nominal, QC dimensional deviation, short-circuit pulse %,
wire breaks, and hours since each part was replaced.

Hidden damage D in [0, 1] accumulates per part; D = 1 is end of life (part replaced, downtime logged).

| Part | Base life (cutting h) | Published reference | Simulated mean life | What wears it (simulator) | What reveals it |
|---|---|---|---|---|---|
| Power-feed contacts | 90 | indexed every 50-100 h [MMS]; inspect 80-100 h [WSM] | about 73 h | discharge power², duty cycle, wire breaks | speed loss [CNCI], short-circuit % |
| Dielectric filter | 500 | 100-1000 h, aluminium shortens it [WSM]; ~500 h [EDMZAP] | about 316 h | removed volume x material debris factor | filter pressure drop |
| DI resin | 600 | ~500 h, swap when conductivity rises [EDMZAP] | about 463 h | water temperature, dirty filter [CNCI] | conductivity drift |
| Diamond wire guides | 2400 | inspect every 2000 h [WSM] | about 2190 h | wire tension, taper cutting, breaks | QC deviation, kerf growth |

Wire breaks are Poisson events whose rate rises with pulse-on time, falls with pulse-off time and servo
voltage (direction from Abhilash & Chakradhar, IIT Palakkad), and rises with thick work, worn contacts,
clogged filters and high conductivity [CNCI]. Discharge power and MRR for each job come from the D2
quality model, so wear in the simulator responds to the real settings-power relationship.

All tunable numbers live in `src/wedm/config.py`, each cited or marked ASSUMPTION.

## 3. Models

### 3.1 Cut-quality model (16 runs)
Three small-data models compared by leave-one-out CV: quadratic RSM (ridge), Gaussian process (ARD Matern 5/2),
random forest. MRR is modelled in log space. The best model per response is kept (GP for Ra, power, MRR; RF for
kerf). The GP also gives a 95% band shown in the app.

| Response | Best model | LOOCV R² | LOOCV MAPE |
|---|---|---|---|
| Ra | GP | 0.99 | 3.1% |
| Kerf | RF | 0.83 | 1.4% |
| Power | GP | 0.97 | 1.1% |
| MRR | GP | 0.99 | 4.6% |

### 3.2 Remaining useful life (RUL), one LightGBM model per part
* Target: cutting hours left after the logged shift, capped at 1.3x base life (piece-wise linear RUL, standard
  in prognostics).
* Features: current shift values, 6-shift rolling means and slopes of every condition signal, hours since
  replacement, energy through the contacts since the last change, aluminium hours on the current filter.
* Validation: GroupKFold by machine (4 folds), so every score is on machines never seen in training.
* Baseline: the fixed-interval rule shops use today (RUL = nominal life - hours since change).

| Part | Model MAE | Fixed-interval MAE | Model MAE near failure |
|---|---|---|---|
| Power-feed contacts | 7.0 h | 21.4 h | 5.5 h |
| Dielectric filter | 28.4 h | 175.3 h | 16.7 h |
| DI resin | 33.9 h | 144.2 h | 15.8 h |
| Diamond wire guides | 106.0 h | 353.4 h | 29.6 h |

### 3.3 Wire-break risk for the next job
LightGBM classifier on the machine's current state plus the planned job's settings. Held-out-machine ROC-AUC
0.76, PR-AUC 0.67 (base rate 0.38). A wire break is partly random, so this is a risk score, not a certainty.

### 3.4 Explanations and actions
* SHAP (TreeExplainer) gives global and per-prediction drivers.
* The recommendation engine flags parts below warning/critical thresholds, names the top SHAP drivers, prices
  "fail vs plan", and bundles parts due within one shift into the same stop.
* Safer settings: grid search over the validated window keeps predicted Ra <= target and minimises
  break risk + 0.25 x % MRR lost (weight is tunable).

### 3.5 Backtest
Replaying held-out predictions as a policy ("plan the change when predicted RUL <= critical threshold"):
contacts 80% of failures caught in time, filter 98%, resin 100%, guides 100%. Contacts are hardest because
one long shift can consume a large part of their 70-90 h life.

## 3.6 Deep-learning benchmark on real data (NASA C-MAPSS)
To show the RUL methods hold up on **real** run-to-failure data, the same model families are benchmarked
on NASA C-MAPSS FD001-FD004 (Saxena et al. 2008) using the standard protocol:
* RUL capped at 125 cycles (piece-wise linear target); test truth also capped, as in most published work
* constant / two-level sensors dropped (FD001 keeps the usual 14); FD002/FD004 sensors z-normalised **per
  operating condition** (6 flight regimes recovered from the 3 settings) plus a one-hot condition context
* 30-cycle windows; score = RMSE and NASA asymmetric score on the last window of every official test engine
* training engines split 70 / 15 / 15 into fit / validation (early stopping + Optuna) / calibration (conformal)

Models: LightGBM on window statistics (last, mean, std, slope per sensor), LSTM, causal dilated TCN, and a
pre-norm Transformer encoder. All are trained with AdamW, one-cycle LR, gradient clipping, Gaussian input jitter,
mixed precision on GPU, early stopping, and 5 seeds. Ensembles average models with equal weights.
Uncertainty: Mondrian split-conformal 90% intervals binned by predicted RUL (0-40, 40-80, 80+), with empirical
test coverage reported. Hyper-parameters are tuned with Optuna (TPE + median pruning) on validation engines only.

The same LSTM/TCN/Transformer models are also trained as **multi-task** predictors (all 4 wear parts at once)
on 12-shift windows of the wire EDM fleet and compared with per-part LightGBM on the same 6 held-out machines.

## 4. Limitations (state these in the report)
1. Machine-life results come from simulated data. They show the method works and is ready for real data;
   they are not measured performance on Ruturaj's machines.
2. The cut-quality model is trained on one D2 study (16 runs, one machine). Other materials are scaled
   by assumed MRR factors. Mitsubishi and Fanuc controllers use coded technology settings, so a
   mapping from their E-codes / condition numbers to µs/V/N is needed on the shop floor.
3. Costs (₹ per hour downtime, part prices) are placeholders to be replaced with shop figures.

## 5. Path to deployment at the shop
1. Start logging with `templates/shop_shift_log_template.csv` (one row per machine per shift, about 2 min).
2. After about 3 months (several contact/filter life cycles), retrain: replace the simulated logs with real logs
   and run `scripts/03_train_health_models.py`. Simulated data can be kept as a prior (pre-training).
3. Run a few D2 test cuts on the Mitsubishi machines at 4-6 setting combinations to recalibrate the
   quality model to their controllers.

## References
* [AFR25] Afridi et al. 2025, Int. J. Precis. Eng. Manuf., doi:10.1007/s12541-024-01203-4
* [ABH] Abhilash P.M., Chakradhar D. (IIT Palakkad), wire-breakage prediction during WEDM using ML classifiers,
  J. Braz. Soc. Mech. Sci. Eng. (2021) doi:10.1007/s40430-021-02805-z; and failure prediction via sensor fusion and
  pulse-train analysis, Int. J. Adv. Manuf. Technol. (2022)
* [MMS] Modern Machine Shop, "Buying a Wire EDM, Part 4: Dielectric Fluid & Maintenance"
* [WSM] WSM Technology, "Mitsubishi Wire EDM Troubleshooting: Common Problems & Solutions"
* [EDMZAP] EDMZap, "Wire EDM Parts That Reduce Downtime"
* [CNCI] cncedmmachine.in, "Wire EDM Consumables: What to Replace and When" and "Wire EDM Machine Maintenance Checklist"
* Lundberg & Lee 2017, "A Unified Approach to Interpreting Model Predictions" (SHAP)
* Ke et al. 2017, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree"
* Saxena, Goebel, Simon, Eklund 2008, "Damage propagation modeling for aircraft engine run-to-failure simulation" (C-MAPSS)
* Javanmardi & Hullermeier 2023, "Conformal prediction intervals for remaining useful lifetime estimation", IJPHM 14(2)
* Bai, Kolter, Koltun 2018, "An empirical evaluation of generic convolutional and recurrent networks" (TCN)
* Akiba et al. 2019, "Optuna: A next-generation hyperparameter optimization framework"
* Ruturaj Wirecut machine list: ruturajwirecut.com/infrastructure
