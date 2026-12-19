"""Step 8 - figures for the C-MAPSS benchmark and the wire EDM deep-model comparison."""
import json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "cmapss"
F = ROOT / "reports" / "figures"
F.mkdir(parents=True, exist_ok=True)
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlecolor": TXT, "axes.axisbelow": True, "figure.dpi": 130,
                     "savefig.bbox": "tight"})
NICE = {"lgbm": "LightGBM", "lstm": "LSTM", "tcn": "TCN", "transformer": "Transformer",
        "deep_ensemble": "Deep ensemble", "blend_all": "Blend (all)"}

if not (R / "summary.csv").exists():
    sys.exit("No benchmark results yet - run scripts/05_cmapss_benchmark.py first.")
summ = pd.read_csv(R / "summary.csv")
meta = json.loads((R / "run_meta.json").read_text())
tag = "" if meta["profile"] == "full" else "  [SMOKE RUN - not final]"
lit = pd.read_csv(R / "literature.csv")
subsets = sorted(summ.subset.unique())
order = [m for m in ["lgbm", "lstm", "tcn", "transformer", "deep_ensemble", "blend_all"] if m in set(summ.model)]

# 1. RMSE by subset and model, with published references as markers
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(subsets))
w = 0.8 / len(order)
for i, m in enumerate(order):
    d = summ[summ.model == m].set_index("subset").reindex(subsets)
    ax.bar(x + (i - (len(order) - 1) / 2) * w, d.rmse_mean, w * 0.92, yerr=d.rmse_std.fillna(0),
           color=S[i], label=NICE[m], error_kw=dict(lw=0.8, ecolor="#444"))
for j, (_, r) in enumerate(lit.iterrows()):
    vals = [r.get(s, np.nan) for s in subsets]
    ax.scatter(x + 0.45, vals, marker=["_", "x", "+", "*"][j % 4], s=110, color="#444", zorder=4,
               label=f"Published: {r['method']}")
ax.set_xticks(x, subsets)
ax.set_ylabel("Test RMSE (cycles) - lower is better")
ax.set_title("NASA C-MAPSS: test RMSE by model (mean ± std over seeds)" + tag)
ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.savefig(F / "09_cmapss_rmse_comparison.png"); plt.close(fig)

# 2. Last-cycle predictions with 90% conformal intervals (sorted by true RUL)
fig, axes = plt.subplots(1, len(subsets), figsize=(4 * len(subsets), 3.6), sharey=True)
axes = np.atleast_1d(axes)
for ax, s in zip(axes, subsets):
    p = R / f"test_last_{s}.csv"
    if not p.exists():
        continue
    d = pd.read_csv(p).sort_values("y_true").reset_index(drop=True)
    cov = np.mean((d.y_true >= d.lo90) & (d.y_true <= d.hi90))
    ax.fill_between(d.index, d.lo90, d.hi90, color=S[0], alpha=0.18, lw=0, label="90% interval")
    ax.plot(d.index, d.pred, ".", color=S[0], ms=4, label="Predicted")
    ax.plot(d.index, d.y_true, color=TXT, lw=1.6, label="True RUL")
    ax.set_title(f"{s}  (coverage {cov:.0%})")
    ax.set_xlabel("Test engines, sorted by true RUL")
axes[0].set_ylabel("RUL (cycles)")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("Calibrated uncertainty: conformal 90% prediction intervals" + tag, fontweight="bold", color=TXT)
fig.tight_layout()
fig.savefig(F / "10_cmapss_conformal_intervals.png"); plt.close(fig)

# 3. One engine trajectory per subset
fig, axes = plt.subplots(1, len(subsets), figsize=(4 * len(subsets), 3.4), sharey=True)
axes = np.atleast_1d(axes)
for ax, s in zip(axes, subsets):
    p = R / f"test_trajectories_{s}.csv.gz"
    if not p.exists():
        continue
    t = pd.read_csv(p)
    u = t.groupby("unit").cycle.max().sort_values().index[-1]   # longest test engine
    g = t[t.unit == u]
    ax.fill_between(g.cycle, g.lo90, g.hi90, color=S[2], alpha=0.2, lw=0)
    ax.plot(g.cycle, g.pred, color=S[2], lw=2, label="Predicted (90% band)")
    ax.plot(g.cycle, g.y_true, color=TXT, lw=1.4, ls="--", label="True RUL (capped 125)")
    ax.set_title(f"{s}, engine {u}")
    ax.set_xlabel("Cycle")
axes[0].set_ylabel("RUL (cycles)")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("Remaining-life prediction over one engine's life" + tag, fontweight="bold", color=TXT)
fig.tight_layout()
fig.savefig(F / "11_cmapss_engine_trajectories.png"); plt.close(fig)

# 4. Wire EDM: deep multi-task vs LightGBM
p = ROOT / "results" / "wedm_deep" / "mae_by_component.csv"
if p.exists():
    d = pd.read_csv(p, index_col=0)
    rel = d.div(d["lightgbm (per part)"], axis=0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(rel))
    w = 0.8 / len(rel.columns)
    for i, c in enumerate(rel.columns):
        ax.bar(x + (i - (len(rel.columns) - 1) / 2) * w, rel[c], w * 0.92, color=S[i], label=c)
    ax.axhline(1, color="#444", lw=0.8)
    ax.set_xticks(x, [i.replace("_", " ") for i in rel.index])
    ax.set_ylabel("MAE relative to LightGBM (<1 = better)")
    ax.set_title("Wire EDM fleet: deep multi-task models vs LightGBM (held-out machines)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(F / "12_wedm_deep_vs_lgbm.png"); plt.close(fig)
print("figures saved to reports/figures/")

# 5. Write the benchmark table into README.md between the markers (so the README is never stale)
readme = ROOT / "README.md"
if readme.exists():
    t = summ.pivot(index="model", columns="subset", values="rmse_mean").reindex(order)
    sd = summ.pivot(index="model", columns="subset", values="rmse_std").reindex(order)
    lines = ["| Model | " + " | ".join(subsets) + " |", "|---|" + "---|" * len(subsets)]
    for m in order:
        cells = []
        for s_ in subsets:
            v, e = t.loc[m, s_], sd.loc[m, s_]
            cells.append(f"{v:.2f}" + (f" ± {e:.2f}" if pd.notna(e) else ""))
        best = {s_: t[s_].min() for s_ in subsets}
        cells = [f"**{c}**" if abs(t.loc[m, s_] - best[s_]) < 1e-9 else c for c, s_ in zip(cells, subsets)]
        lines.append(f"| {NICE[m]} | " + " | ".join(cells) + " |")
    for _, r in lit.iterrows():
        lines.append(f"| *Published: {r['method']}* | " + " | ".join(f"*{r[s_]:.2f}*" for s_ in subsets) + " |")
    cov = summ.dropna(subset=["pi90_coverage"])
    cov = cov[cov.model == cov.model.iloc[-1]] if len(cov) else cov
    note = (f"\n\nRun: `{meta['profile']}` profile on `{meta['device']}`, {meta['seeds']} seed(s). "
            + ("" if meta["profile"] == "full" else "**Smoke-test numbers. Run the GPU benchmark for final results.** ")
            + ("90% conformal interval coverage on test: "
               + ", ".join(f"{r.subset} {r.pi90_coverage:.0%}" for r in cov.itertuples()) + "." if len(cov) else ""))
    block = "\n".join(lines) + note
    txt = readme.read_text()
    a, b = "<!-- CMAPSS_RESULTS_START -->", "<!-- CMAPSS_RESULTS_END -->"
    if a in txt and b in txt:
        readme.write_text(txt.split(a)[0] + a + "\n" + block + "\n" + b + txt.split(b)[1])
        print("README benchmark table updated")
