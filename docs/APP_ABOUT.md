### What this app does

**WEDM-HealthGuard** predicts how much life is left in a wire EDM machine's wear parts, explains *why*,
and recommends what to do. It also predicts cut quality for D2 tool steel and suggests safer settings.

| Tab | Use it for |
|---|---|
| 🩺 Machine health | Remaining cutting hours for contacts, filter, resin and guides; prioritised actions with ₹ impact |
| 📈 Trends & drivers | Condition signals over time and the SHAP factors shortening each part's life |
| 🧪 Plan a job | Predicted Ra, kerf, MRR, cutting time and wire-break risk; safer settings if needed |
| 🚀 Deep-learning benchmark | LightGBM vs LSTM / TCN / Transformer on NASA C-MAPSS (real data) with 90% conformal intervals |

### Data behind it
* **Cut quality:** real experiments on AISI D2 steel (Afridi et al., 2025, 16 runs).
* **Machine life:** a fleet simulator grounded in published maintenance intervals and wire-break research,
  because no public wire EDM wear dataset exists. The demo fleet is simulated. Upload your own shift log
  (template in the sidebar) to analyse real machines.

### Important
Machine-life accuracy figures are from held-out *simulated* machines. Retrain on real shop logs before
relying on the hour counts. Costs and some wear factors are editable assumptions in `src/wedm/config.py`.
