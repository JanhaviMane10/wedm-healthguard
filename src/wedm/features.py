"""Feature engineering from shift logs.

Only columns a shop can actually record are used: settings, job info, water
conductivity, filter pressure, QC deviation, cutting speed, wire breaks, and the
hours since each part was last replaced. Hidden simulator damage (_D_*) is never used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

KEYS = config.COMPONENT_KEYS
SIGNALS = ["speed_ratio", "conductivity_us_cm", "filter_dp_kgf_cm2", "qc_dim_dev_um", "short_ratio_pct"]
WINDOW = 6  # last 6 cutting shifts (~3 days)

JOB_COLS = ["thickness_mm", "taper_cut", "on_us", "off_us", "sv_v", "wt_n"]
CAT_COLS = ["machine_type", "material"]


def _slope(a: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    if len(a) < 3:
        return 0.0
    x = np.arange(len(a))
    return float(np.polyfit(x, a, 1)[0])


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds rolling health features per machine (computed on cutting shifts only)."""
    df = df.sort_values(["machine_id", "day", "shift"]).copy()
    cut = df["cut_hours"] > 0
    out = []
    for _, g in df.groupby("machine_id", sort=False):
        g = g.copy()
        gc = g[g.cut_hours > 0]
        feats = pd.DataFrame(index=gc.index)
        for s in SIGNALS:
            r = gc[s].rolling(WINDOW, min_periods=1)
            feats[f"{s}_mean{WINDOW}"] = r.mean()
            feats[f"{s}_slope{WINDOW}"] = gc[s].rolling(WINDOW, min_periods=3).apply(_slope, raw=True)
        bph = gc["wire_breaks"] / gc["cut_hours"]
        feats[f"breaks_per_h_mean{WINDOW}"] = bph.rolling(WINDOW, min_periods=1).mean()
        # energy delivered through the contacts since last contact change (kWh)
        e = gc["power_w"] * gc["cut_hours"] / 1000
        seg = (gc["hrs_since_power_feed_contact"] < gc["hrs_since_power_feed_contact"].shift(1)).cumsum()
        feats["kwh_since_contact"] = e.groupby(seg).cumsum()
        alu = (gc["material"] == "Aluminium") * gc["cut_hours"]
        segf = (gc["hrs_since_filter"] < gc["hrs_since_filter"].shift(1)).cumsum()
        feats["alu_hours_since_filter"] = alu.groupby(segf).cumsum()
        g = g.join(feats)
        g[feats.columns] = g[feats.columns].ffill()
        out.append(g)
    res = pd.concat(out).loc[df.index]
    res[[c for c in res.columns if c.endswith(f"slope{WINDOW}")]] = \
        res[[c for c in res.columns if c.endswith(f"slope{WINDOW}")]].fillna(0)
    return res


def health_feature_cols() -> list[str]:
    cols = list(JOB_COLS) + ["cut_hours", "water_temp_c", "power_w"] + SIGNALS + ["wire_breaks"]
    cols += [f"hrs_since_{k}" for k in KEYS]
    for s in SIGNALS:
        cols += [f"{s}_mean{WINDOW}", f"{s}_slope{WINDOW}"]
    cols += [f"breaks_per_h_mean{WINDOW}", "kwh_since_contact", "alu_hours_since_filter"]
    return cols + CAT_COLS


def break_risk_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Pairs the machine's health state (this shift) with the NEXT planned job's
    settings, label = wire break during that next job. Useful before starting a job."""
    df = df.sort_values(["machine_id", "day", "shift"])
    parts = []
    for _, g in df.groupby("machine_id", sort=False):
        gc = g[g.cut_hours > 0].copy()
        nxt = gc[JOB_COLS + ["material", "cut_hours", "wire_breaks"]].shift(-1)
        state_cols = [c for c in health_feature_cols() if c not in JOB_COLS + ["material"]]
        state = gc[state_cols + ["machine_id", "day"]].copy()
        for c in JOB_COLS + ["material"]:
            state[f"next_{c}"] = nxt[c]
        state["next_cut_hours"] = nxt["cut_hours"]
        state["y_break"] = (nxt["wire_breaks"] > 0).astype(float).where(nxt["wire_breaks"].notna())
        parts.append(state.dropna(subset=["y_break"]))
    return pd.concat(parts)


def break_feature_cols() -> list[str]:
    state_cols = [c for c in health_feature_cols() if c not in JOB_COLS + ["material"]]
    return state_cols + [f"next_{c}" for c in JOB_COLS] + ["next_material", "next_cut_hours"]


CATEGORIES = {
    "machine_type": list(config.MACHINES),
    "material": list(config.MATERIALS),
    "next_material": list(config.MATERIALS),
}


def to_model_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """Fixed category lists so training and the live app encode identically."""
    X = X.copy()
    for c, cats in CATEGORIES.items():
        if c in X.columns:
            X[c] = pd.Categorical(X[c], categories=cats)
    return X
