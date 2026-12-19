"""Turns model outputs into decisions an operator / supervisor can act on.

For one machine's latest logged shift:
  * remaining life of every wear part + overall health index
  * the factors driving each prediction (SHAP, local)
  * wire-break risk for the next planned job and a safer setting suggestion that
    keeps surface finish within target (uses the D2 quality model)
  * a prioritised action list with cost of acting vs not acting
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import shap

from . import config
from .features import JOB_COLS, break_feature_cols, health_feature_cols, to_model_matrix
from .health_models import RUL_CAP
from .quality_model import QualityModel

KEYS = config.COMPONENT_KEYS

# Human-readable names for features (for explanations)
PRETTY = {
    "hrs_since_power_feed_contact": "hours since contact change",
    "hrs_since_filter": "hours since filter change",
    "hrs_since_di_resin": "hours since resin change",
    "hrs_since_wire_guide": "hours since guide change",
    "kwh_since_contact": "spark energy through contacts",
    "alu_hours_since_filter": "aluminium hours on this filter",
    "speed_ratio_mean6": "cutting-speed ratio (6-shift avg)",
    "speed_ratio_slope6": "cutting-speed trend",
    "conductivity_us_cm_mean6": "water conductivity (avg)",
    "conductivity_us_cm_slope6": "water conductivity trend",
    "filter_dp_kgf_cm2_mean6": "filter pressure drop (avg)",
    "filter_dp_kgf_cm2_slope6": "filter pressure trend",
    "qc_dim_dev_um_mean6": "QC dimensional deviation (avg)",
    "qc_dim_dev_um_slope6": "QC deviation trend",
    "short_ratio_pct_mean6": "short-circuit pulses % (avg)",
    "short_ratio_pct_slope6": "short-circuit trend",
    "breaks_per_h_mean6": "recent wire breaks per hour",
    "speed_ratio": "cutting-speed ratio", "conductivity_us_cm": "water conductivity",
    "filter_dp_kgf_cm2": "filter pressure drop", "qc_dim_dev_um": "QC dimensional deviation",
    "short_ratio_pct": "short-circuit pulses %", "wire_breaks": "wire breaks this shift",
    "cut_hours": "cutting hours this shift",
    "power_w": "discharge power", "water_temp_c": "water temperature",
    "on_us": "pulse-on time", "off_us": "pulse-off time", "sv_v": "servo voltage", "wt_n": "wire tension",
    "thickness_mm": "job thickness", "taper_cut": "taper cutting",
    "next_on_us": "planned pulse-on", "next_off_us": "planned pulse-off", "next_sv_v": "planned servo voltage",
    "next_wt_n": "planned wire tension", "next_thickness_mm": "planned thickness",
    "next_taper_cut": "planned taper cut", "next_material": "planned material", "next_cut_hours": "planned job hours",
}

ACTIONS = {
    "power_feed_contact": "Index (rotate) or replace the carbide power-feed contacts; re-check wire verticality.",
    "filter": "Replace the dielectric filter cartridges; schedule aluminium jobs right after a fresh filter.",
    "di_resin": "Replace DI resin and check the chiller - conductivity is drifting above set point.",
    "wire_guide": "Inspect upper/lower diamond guides for concentricity and replace if worn; verify with a QC test cut.",
}


def pretty(c: str) -> str:
    return PRETTY.get(c, c.replace("_", " "))


@dataclass
class HealthReport:
    machine_id: str
    rul: dict
    health_index: float
    drivers: dict = field(default_factory=dict)
    actions: list = field(default_factory=list)


class Advisor:
    def __init__(self, models: dict, qm: QualityModel):
        self.models = models
        self.qm = qm
        self._explainers = {}

    def _explainer(self, name):
        if name not in self._explainers:
            self._explainers[name] = shap.TreeExplainer(self.models[name])
        return self._explainers[name]

    # ---------------- machine health ----------------
    def assess(self, row: pd.Series, top_n: int = 4) -> HealthReport:
        X = to_model_matrix(pd.DataFrame([row[health_feature_cols()]]))
        rul, drivers = {}, {}
        for k in KEYS:
            m = self.models[f"rul_{k}"]
            rul[k] = float(np.clip(m.predict(X)[0], 0, RUL_CAP[k]))
            sv = self._explainer(f"rul_{k}").shap_values(X)[0]
            order = np.argsort(sv)  # most negative = shortens life most
            drivers[k] = [(pretty(X.columns[i]), float(sv[i]), _fmt(row.get(X.columns[i])))
                          for i in order[:top_n] if sv[i] < 0]
        hi = float(np.mean([min(rul[k] / config.COMPONENTS[k]["base_life_h"], 1.0) for k in KEYS]) * 100)
        rep = HealthReport(row["machine_id"], rul, hi, drivers)
        rep.actions = self._maintenance_actions(rul, drivers)
        return rep

    def _maintenance_actions(self, rul, drivers):
        acts = []
        for k in KEYS:
            c = config.COMPONENTS[k]
            unplanned = c["downtime_h"] * config.DOWNTIME_COST_INR_PER_H
            planned = 0.35 * unplanned
            if rul[k] <= config.RUL_CRIT_H[k]:
                pr = "CRITICAL"
            elif rul[k] <= config.RUL_WARN_H[k]:
                pr = "PLAN"
            else:
                continue
            why = ", ".join(d[0] for d in drivers.get(k, [])[:2]) or "accumulated wear"
            acts.append({"priority": pr, "component": c["label"], "due_in_cut_h": round(rul[k], 1),
                         "action": ACTIONS[k], "main_drivers": why,
                         "cost_if_fails_inr": round(unplanned + c["part_cost_inr"]),
                         "cost_if_planned_inr": round(planned + c["part_cost_inr"])})
        # bundle: anything due within one extra shift of the most urgent item
        if acts:
            soon = min(a["due_in_cut_h"] for a in acts)
            for a in acts:
                a["bundle_with_next_stop"] = a["due_in_cut_h"] <= soon + config.SHIFT_HOURS
        order = {"CRITICAL": 0, "PLAN": 1}
        return sorted(acts, key=lambda a: (order[a["priority"]], a["due_in_cut_h"]))

    # ---------------- wire-break risk for a planned job ----------------
    def _break_X(self, state: pd.Series, job: dict):
        d = {c: state[c] for c in break_feature_cols() if not c.startswith("next_")}
        for c in JOB_COLS + ["material"]:
            d[f"next_{c}"] = job[c]
        d["next_cut_hours"] = job.get("cut_hours", config.SHIFT_HOURS * 0.75)
        return to_model_matrix(pd.DataFrame([d])[break_feature_cols()])

    def break_risk(self, state: pd.Series, job: dict) -> float:
        return float(self.models["break_risk"].predict_proba(self._break_X(state, job))[0, 1])

    def break_drivers(self, state, job, top_n=4):
        X = self._break_X(state, job)
        sv = self._explainer("break_risk").shap_values(X)
        sv = sv[1][0] if isinstance(sv, list) else sv[0]
        order = np.argsort(-sv)
        return [(pretty(X.columns[i]), float(sv[i])) for i in order[:top_n] if sv[i] > 0]

    def safer_settings(self, state: pd.Series, job: dict, ra_max: float | None = None, n_grid: int = 6):
        """Search the Afridi process window for settings that cut wire-break risk while
        keeping predicted Ra <= ra_max and losing as little removal rate as possible."""
        b = config.PARAM_BOUNDS
        grid = np.array(np.meshgrid(*[np.linspace(*b[k], n_grid) for k in ["on_us", "off_us", "sv_v", "wt_n"]],
                                    indexing="ij")).reshape(4, -1).T
        cand = pd.DataFrame(grid, columns=["on_us", "off_us", "sv_v", "wt_n"])
        q = self.qm.predict(cand)
        cand = pd.concat([cand, q], axis=1)
        base_q = self.qm.predict(pd.DataFrame([{k: job[k] for k in ["on_us", "off_us", "sv_v", "wt_n"]}])).iloc[0]
        ra_max = ra_max if ra_max is not None else float(base_q["ra_um"])
        cand = cand[cand.ra_um <= ra_max + 1e-9]
        if cand.empty:
            return None
        cand = cand.reset_index(drop=True)
        # batch risk prediction: same machine state, candidate settings swapped in
        Xall = pd.concat([self._break_X(state, job)] * len(cand), ignore_index=True)
        for k in ["on_us", "off_us", "sv_v", "wt_n"]:
            Xall[f"next_{k}"] = cand[k].values
        cand["break_risk"] = self.models["break_risk"].predict_proba(Xall)[:, 1]
        base_risk = self.break_risk(state, job)
        mat_f = config.MATERIALS[job["material"]]["mrr_factor"]
        cand["mrr_change_pct"] = (cand.mrr_mm3_s / base_q.mrr_mm3_s - 1) * 100
        # trade-off: 1 %-point of break risk ~ 4 % of removal rate (ASSUMPTION, tunable)
        cand["score"] = cand.break_risk * 100 + 0.25 * (-cand.mrr_change_pct).clip(lower=0)
        best = cand.sort_values("score").iloc[0]
        return {
            "current": {"risk": base_risk, "ra_um": float(base_q.ra_um), "mrr_mm3_s": float(base_q.mrr_mm3_s) * mat_f},
            "suggested": {k: round(float(best[k]), 2) for k in ["on_us", "off_us", "sv_v", "wt_n"]},
            "suggested_risk": float(best.break_risk), "suggested_ra_um": float(best.ra_um),
            "suggested_mrr_mm3_s": float(best.mrr_mm3_s) * mat_f, "mrr_change_pct": float(best.mrr_change_pct),
        }


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return round(float(v), 2)
    return v
