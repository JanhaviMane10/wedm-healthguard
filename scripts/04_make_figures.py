"""Step 4 - report figures (saved to reports/figures/)."""
import json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_curve

from wedm import config, health_models as hm
from wedm import quality_model as qmod
from wedm.features import health_feature_cols, to_model_matrix
from wedm.recommend import pretty

# Validated default categorical palette (light mode), fixed order
S = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2,
    "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.axisbelow": True, "axes.titlecolor": TXT, "figure.dpi": 130, "savefig.bbox": "tight",
})
F = config.FIGURES
F.mkdir(parents=True, exist_ok=True)
LABEL = {k: config.COMPONENTS[k]["label"] for k in config.COMPONENT_KEYS}


def save(fig, name):
    fig.savefig(F / name)
    plt.close(fig)
    print("saved", name)


# ---------------- 1. Quality model: LOOCV comparison ----------------
rep = json.loads((config.MODELS / "quality_model_report.json").read_text())
cv = pd.DataFrame(rep["loocv"])
names = {"ra_um": "Ra", "kerf_um": "Kerf", "power_w": "Power", "mrr_mm3_s": "MRR"}
fig, ax = plt.subplots(figsize=(7, 3.4))
models = ["RSM", "GP", "RF"]
x = np.arange(4)
for i, m in enumerate(models):
    v = cv[cv.model == m].set_index("target").loc[list(names), "loocv_r2"].values
    ax.bar(x + (i - 1) * 0.26, v, 0.24, color=S[i], label=m, edgecolor="white", linewidth=1)
ax.set_xticks(x, [names[t] for t in names])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Leave-one-out R²")
ax.set_title("D2 cut-quality model: GP generalises best on 16 runs")
ax.legend(frameon=False, ncol=3, loc="lower right")
save(fig, "01_quality_model_loocv.png")

# ---------------- 2. Ra vs MRR trade-off (Pareto) ----------------
qm = qmod.QualityModel.load()
grid = qmod.settings_grid({"on_us": 1.0, "off_us": 1.0, "sv_v": 2.5, "wt_n": 1.0})
pred = pd.concat([grid, qm.predict(grid)], axis=1)
front = qmod.pareto_front(pred)
d2 = qmod.load_d2_data()
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.scatter(pred.ra_um, pred.mrr_mm3_s, s=8, color="#c8c8c8", label="Model: all settings in window")
ax.plot(front.ra_um, front.mrr_mm3_s, color=S[0], lw=2, label="Best trade-off (Pareto front)")
ax.scatter(d2.ra_um, d2.mrr_mm3_s, s=36, color=S[1], edgecolor="white", linewidth=1.5,
           label="Measured (Afridi et al. 2025)", zorder=3)
ax.set_xlabel("Surface roughness Ra (µm)")
ax.set_ylabel("MRR (mm³/s)")
ax.set_title("Finish vs speed on D2: pick a point on the blue line")
ax.legend(frameon=False, fontsize=8.5)
save(fig, "02_ra_vs_mrr_pareto.png")

# ---------------- 3. RUL model vs fixed-interval baseline ----------------
hr = json.loads((config.MODELS / "health_model_report.json").read_text())
rc = pd.DataFrame(hr["rul_cv"])
fig, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(len(rc))
ax.bar(x - 0.2, rc.baseline_fixed_interval_MAE_h / rc.baseline_fixed_interval_MAE_h, 0.38, color="#c8c8c8",
       label="Fixed-interval schedule", edgecolor="white")
ax.bar(x + 0.2, rc.MAE_h / rc.baseline_fixed_interval_MAE_h, 0.38, color=S[0], label="WEDM-HealthGuard model",
       edgecolor="white")
for i, r in rc.iterrows():
    ax.text(i + 0.2, r.MAE_h / r.baseline_fixed_interval_MAE_h + 0.03, f"±{r.MAE_h:.0f} h", ha="center",
            fontsize=8.5, color=TXT)
    ax.text(i - 0.2, 1.03, f"±{r.baseline_fixed_interval_MAE_h:.0f} h", ha="center", fontsize=8.5, color=TXT2)
ax.set_xticks(x, [LABEL[k] for k in rc.component], fontsize=9)
ax.set_ylabel("Remaining-life error (relative)")
ax.set_ylim(0, 1.15)
ax.set_title("Remaining-life error on unseen machines: 3-6x lower than fixed intervals", pad=26)
ax.legend(frameon=False, loc="lower center", fontsize=8.5, ncol=2, bbox_to_anchor=(0.5, 1.0))
save(fig, "03_rul_error_vs_baseline.png")

# ---------------- 4. Life-cycle trace for one held-out machine ----------------
fig, axes = plt.subplots(2, 2, figsize=(10, 6))
for ax, k, c in zip(axes.ravel(), config.COMPONENT_KEYS, S):
    o = pd.read_csv(config.MODELS / f"oof_rul_{k}.csv.gz")
    g = o[o.machine_id == "MV1200S-03"].reset_index(drop=True)
    span = {"power_feed_contact": 120, "filter": 400, "di_resin": 500, "wire_guide": 2400}[k]
    g = g.iloc[: span]
    ax.plot(g.index, g.y_true, color="#9a9a9a", lw=1.5, label="True remaining life")
    ax.plot(g.index, g.y_pred, color=c, lw=2, label="Predicted")
    ax.axhline(config.RUL_CRIT_H[k], color="#ec4647", lw=1, ls="--")
    ax.set_title(LABEL[k])
    ax.set_xlabel("Shift # (machine never seen in training)")
    ax.set_ylabel("Cutting hours left")
    ax.legend(frameon=False, fontsize=8)
fig.suptitle("Predicted vs true remaining life - dashed line = 'act now' threshold", fontweight="bold", color=TXT)
fig.tight_layout()
save(fig, "04_rul_lifecycle_trace.png")

# ---------------- 5. What drives wear (global SHAP) ----------------
df = pd.read_csv(config.DATA_SIM / "fleet_shift_logs.csv.gz")
feat = hm.build_features(df)
models = hm.load_models()
sample = feat[feat.cut_hours > 0].sample(3000, random_state=config.SEED)
X = to_model_matrix(sample[health_feature_cols()])
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, k, c in zip(axes.ravel(), config.COMPONENT_KEYS, S):
    sv = shap.TreeExplainer(models[f"rul_{k}"]).shap_values(X)
    imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values().tail(7)
    ax.barh([pretty(i) for i in imp.index], imp.values, color=c, height=0.6)
    ax.set_title(LABEL[k])
    ax.set_xlabel("Mean |SHAP| (cutting hours)")
    ax.tick_params(axis="y", labelsize=8.5)
fig.suptitle("Factors that most change remaining life (SHAP)", fontweight="bold", color=TXT)
fig.tight_layout()
save(fig, "05_shap_drivers_rul.png")

from wedm.features import break_risk_frame, break_feature_cols
bf = break_risk_frame(feat).sample(3000, random_state=config.SEED)
Xb = to_model_matrix(bf[break_feature_cols()])
svb = shap.TreeExplainer(models["break_risk"]).shap_values(Xb)
svb = svb[1] if isinstance(svb, list) else svb
imp = pd.Series(np.abs(svb).mean(0), index=Xb.columns).sort_values().tail(10)
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh([pretty(i) for i in imp.index], imp.values, color=S[1], height=0.6)
ax.set_xlabel("Mean |SHAP| (log-odds of a wire break)")
ax.set_title("What drives wire breaks on the next job")
save(fig, "06_shap_drivers_wire_break.png")

# ---------------- 6. Break model ROC + backtest ----------------
ob = pd.read_csv(config.MODELS / "oof_break.csv.gz")
fpr, tpr, _ = roc_curve(ob.y, ob.p)
fig, ax = plt.subplots(figsize=(4.4, 4))
ax.plot(fpr, tpr, color=S[0], lw=2, label=f"Model (AUC {hr['break_cv']['ROC_AUC']:.2f})")
ax.plot([0, 1], [0, 1], color="#c8c8c8", lw=1, ls="--", label="Chance")
ax.set_xlabel("False alarm rate")
ax.set_ylabel("Breaks caught")
ax.set_title("Wire-break risk model (unseen machines)")
ax.legend(frameon=False, loc="lower right")
save(fig, "07_break_roc.png")

bt = pd.DataFrame(hr["backtest"])
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh([LABEL[k] for k in bt.component], bt.catch_rate_pct, color=S[2], height=0.55)
for i, r in bt.iterrows():
    ax.text(r.catch_rate_pct - 2, i, f"{r.catch_rate_pct:.0f}%  ({r.caught_in_time}/{r.failures})",
            va="center", ha="right", fontsize=9, color="white", fontweight="bold")
ax.set_xlim(0, 100)
ax.set_xlabel("% of failures flagged before they happened")
ax.set_title("Backtest: failures caught early on held-out machines")
save(fig, "08_backtest_catch_rate.png")
