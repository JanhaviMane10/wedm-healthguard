"""Run-to-failure simulator for a wire EDM shop (Ruturaj Wirecut fleet).

Why a simulator?  No public dataset records wire EDM machine wear over time.
Instead of inventing numbers blindly, the simulator encodes what *is* published:

* consumable lifetimes and inspection intervals (config.COMPONENTS, cited there)
* qualitative failure physics: worn power contacts reduce cutting speed; clogged
  filters and poor water resistivity cause wire breaks; aluminium loads filters fast;
  a clean filter extends resin life; higher pulse-on / lower pulse-off / lower servo
  voltage raise wire-break risk (Abhilash & Chakradhar)
* discharge power and removal rate from the D2 quality model trained on
  Afridi et al. (2025), so wear depends on the *actual* settings used.

Each row = one 8-hour shift on one machine. Hidden damage D in [0, 1] per
component drives what an operator could actually observe and log (speed loss,
filter pressure, water conductivity, QC deviation, wire breaks). Models are trained
only on those observables, never on D.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .quality_model import QualityModel

C = config.COMPONENTS
KEYS = config.COMPONENT_KEYS

# Reference stress point = centre of the Afridi window
REF = {"on_us": 8.0, "off_us": 13.0, "sv_v": 42.5, "wt_n": 10.5}


def _sample_settings(rng, n, aggressiveness):
    """Operator settings for n jobs. aggressive operators push ON up / OFF down."""
    lo, hi = config.PARAM_BOUNDS["on_us"]
    on = np.clip(rng.normal(6.5 + 4.0 * aggressiveness, 2.8, n), lo, hi)
    lo, hi = config.PARAM_BOUNDS["off_us"]
    off = np.clip(rng.normal(13.5 - 2.0 * aggressiveness, 1.6, n), lo, hi)
    lo, hi = config.PARAM_BOUNDS["sv_v"]
    sv = np.clip(rng.normal(43.0 - 4.0 * aggressiveness, 4.0, n), lo, hi)
    lo, hi = config.PARAM_BOUNDS["wt_n"]
    wt = np.clip(rng.normal(10.5, 0.9, n), lo, hi)
    return on, off, sv, wt


def simulate(qm: QualityModel, days: int = config.SIM_DAYS, seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---- fleet ----------------------------------------------------------
    fleet = []
    for mtype, spec in config.MACHINES.items():
        for i in range(spec["count_sim"]):
            fleet.append({
                "machine_id": f"{mtype.split()[-1]}-{i + 1:02d}",
                "machine_type": mtype,
                "life_mult": spec["life_mult"],
                "z_max": spec["z_travel_mm"],
                "utilisation": rng.uniform(0.45, 0.92),
                "aggressiveness": rng.uniform(0.0, 1.0),
                "unit_life": {k: rng.lognormal(0, 0.12) for k in KEYS},  # part-to-part spread
            })
    M = len(fleet)
    mat_names = list(config.MATERIALS)
    mat_p = np.array([config.MATERIALS[m]["p"] for m in mat_names])
    mat_p = mat_p / mat_p.sum()

    D = {k: rng.uniform(0, 0.6, M) for k in KEYS}           # start mid-life, random
    unit = {k: np.array([f["unit_life"][k] for f in fleet]) for k in KEYS}
    hours_since = {k: D[k] * C[k]["base_life_h"] for k in KEYS}
    cum_hours = np.zeros(M)
    life_mult = np.array([f["life_mult"] for f in fleet])
    util = np.array([f["utilisation"] for f in fleet])
    aggr = np.array([f["aggressiveness"] for f in fleet])
    z_max = np.array([f["z_max"] for f in fleet])

    # fresh-machine nominal speed for every possible job comes from the quality model
    rows = []
    n_steps = days * config.SHIFTS_PER_DAY
    for step in range(n_steps):
        day = step // config.SHIFTS_PER_DAY
        shift = step % config.SHIFTS_PER_DAY + 1
        doy = day % 365
        # Kolhapur climate: hot Apr-May, mild Dec-Jan (ambient drives water temp)
        ambient = 27 + 6 * np.sin(2 * np.pi * (doy - 30) / 365) + rng.normal(0, 1.5, M)
        sunday = (day % 7) == 6

        material_idx = rng.choice(len(mat_names), size=M, p=mat_p)
        mrr_factor = np.array([config.MATERIALS[mat_names[j]]["mrr_factor"] for j in material_idx])
        debris_factor = np.array([config.MATERIALS[mat_names[j]]["debris_factor"] for j in material_idx])
        thickness = np.clip(rng.lognormal(np.log(30), 0.55, M), 5, z_max - 5)
        taper = (rng.random(M) < 0.15).astype(float)
        on, off, sv, wt = _sample_settings(rng, M, aggr)
        X = pd.DataFrame({"on_us": on, "off_us": off, "sv_v": sv, "wt_n": wt})
        q = qm.predict(X)
        power = q["power_w"].values
        mrr_nom = q["mrr_mm3_s"].values * mrr_factor               # mm^3/s, fresh machine
        ra_nom = q["ra_um"].values

        cut_h = np.where(sunday, 0.0, np.clip(rng.normal(util * config.SHIFT_HOURS, 0.8), 0, config.SHIFT_HOURS))

        # ---- observable symptoms of hidden damage --------------------------
        speed_loss = 0.18 * D["power_feed_contact"] ** 2 + 0.06 * np.clip(D["filter"] - 0.6, 0, None)
        mrr_obs = mrr_nom * (1 - speed_loss) * rng.lognormal(0, 0.04, M)
        # cutting speed (mm/min) = MRR / (kerf * thickness); kerf ~0.33 mm
        kerf_mm = q["kerf_um"].values / 1000 * (1 + 0.04 * D["wire_guide"] ** 2)
        speed_nom = mrr_nom * 60 / (kerf_mm * thickness)
        speed_obs = mrr_obs * 60 / (kerf_mm * thickness)
        water_temp = ambient - 3 + 0.0006 * power + rng.normal(0, 0.6, M)   # chiller holds it near ambient
        cond_set = 8.0
        conductivity = (cond_set + 55 * np.clip(D["di_resin"] - 0.65, 0, None) ** 1.6
                        + 0.08 * (water_temp - 22) + rng.normal(0, 0.5, M))
        filter_dp = 0.25 + 1.7 * D["filter"] ** 1.8 + rng.normal(0, 0.04, M)          # kgf/cm^2
        dim_dev = 2.0 + 14 * D["wire_guide"] ** 2.2 + 1.5 * taper + rng.normal(0, 0.7, M)  # um on QC part
        short_ratio = np.clip(4 + 10 * D["power_feed_contact"] ** 2 + 6 * np.clip(D["filter"] - 0.5, 0, None)
                              + 0.6 * (REF["sv_v"] - sv) / 5 + rng.normal(0, 0.8, M), 0, None)  # % pulses

        # ---- wire breaks (Poisson, per cutting hour) ----------------------
        z = (-3.55
             + 0.55 * (on - REF["on_us"]) / 4        # more pulse energy -> breaks  [ABH]
             - 0.45 * (off - REF["off_us"]) / 2      # shorter pause -> breaks       [ABH]
             - 0.35 * (sv - REF["sv_v"]) / 5         # tighter gap -> breaks         [ABH]
             + 0.25 * (wt - REF["wt_n"]) / 1.5
             + 0.35 * np.log(thickness / 30)          # thick work = harder flushing
             + 1.6 * D["power_feed_contact"] ** 3
             + 2.2 * np.clip(D["filter"] - 0.55, 0, None)
             + 0.09 * np.clip(conductivity - 12, 0, None)   # wrong resistivity breaks wire [CNCI]
             + 0.25 * taper)
        break_rate = np.exp(z)
        wire_breaks = rng.poisson(break_rate * cut_h)

        # ---- damage accumulation ------------------------------------------
        duty = on / (on + off)
        duty_ref = REF["on_us"] / (REF["on_us"] + REF["off_us"])
        stress = {
            "power_feed_contact": (power / 2650) ** 2.0 * (duty / duty_ref) ** 0.7 * (1 + 0.15 * wire_breaks),
            "filter": debris_factor * (mrr_obs / 0.12) ** 0.8,
            "di_resin": (1 + 0.035 * (water_temp - 25)) * (1 + 0.6 * D["filter"]),   # clean filter helps resin [CNCI]
            "wire_guide": (wt / REF["wt_n"]) ** 1.5 * (1 + 0.8 * taper) * (1 + 0.05 * wire_breaks),
        }

        rec = {
            "day": day, "shift": shift, "machine_id": [f["machine_id"] for f in fleet],
            "machine_type": [f["machine_type"] for f in fleet],
            "material": [mat_names[j] for j in material_idx], "thickness_mm": thickness.round(1),
            "taper_cut": taper.astype(int), "on_us": on.round(2), "off_us": off.round(2),
            "sv_v": sv.round(1), "wt_n": wt.round(2), "cut_hours": cut_h.round(2),
            "ambient_c": ambient.round(1), "water_temp_c": water_temp.round(1),
            "power_w": power.round(0), "pred_ra_um": ra_nom.round(3),
            "speed_nominal_mm_min": speed_nom.round(3), "speed_obs_mm_min": speed_obs.round(3),
            "speed_ratio": (speed_obs / speed_nom).round(4),
            "conductivity_us_cm": conductivity.round(2), "filter_dp_kgf_cm2": filter_dp.round(3),
            "qc_dim_dev_um": dim_dev.round(2), "short_ratio_pct": short_ratio.round(2),
            "wire_breaks": wire_breaks, "cum_cut_hours": cum_hours.round(2),
        }
        for k in KEYS:
            rec[f"hrs_since_{k}"] = hours_since[k].round(1)
            rec[f"_D_{k}"] = D[k].round(4)           # hidden truth (underscore = never a feature)
        failed_now = {}
        for k in KEYS:
            inc = cut_h / (C[k]["base_life_h"] * life_mult * unit[k]) * stress[k] * rng.lognormal(0, 0.05, M)
            D[k] = D[k] + inc
            hours_since[k] = hours_since[k] + cut_h
            failed_now[k] = D[k] >= 1.0
            rec[f"fail_{k}"] = failed_now[k].astype(int)
        rows.append(pd.DataFrame(rec))

        cum_hours = cum_hours + cut_h
        # run-to-failure: replace on failure only (end-of-life alarm)
        for k in KEYS:
            f = failed_now[k]
            if f.any():
                D[k][f] = 0.0
                hours_since[k][f] = 0.0
                unit[k][f] = rng.lognormal(0, 0.12, f.sum())

    df = pd.concat(rows, ignore_index=True)
    df["cum_cut_hours_end"] = df["cum_cut_hours"] + df["cut_hours"]
    return add_rul_labels(df)


def add_rul_labels(df: pd.DataFrame) -> pd.DataFrame:
    """RUL (cutting hours) = hours from the END of this shift to the next failure
    (i.e. what is left after the shift that was just logged; 0 on the failing shift).
    Rows after a machine's last failure are right-censored -> NaN (excluded from RUL training).
    Also label: any wire break in the NEXT shift with cutting."""
    df = df.sort_values(["machine_id", "day", "shift"]).reset_index(drop=True)
    for k in KEYS:
        rul = np.full(len(df), np.nan)
        for _, g in df.groupby("machine_id", sort=False):
            idx = g.index.values
            fail_time = np.where(g[f"fail_{k}"].values == 1, g["cum_cut_hours_end"].values, np.nan)
            next_fail = pd.Series(fail_time).bfill().values      # time of the next failure
            rul[idx] = next_fail - g["cum_cut_hours_end"].values
        df[f"rul_{k}"] = np.round(rul, 2)
    nxt = []
    for _, g in df.groupby("machine_id", sort=False):
        s = g["wire_breaks"].where(g["cut_hours"] > 0)
        # next shift that actually cut (Sundays have no cutting -> look one further)
        nb = s.shift(-1).where(g["cut_hours"].shift(-1) > 0, s.shift(-2))
        nxt.append((nb > 0).astype(float).where(nb.notna()))
    df["break_next_shift"] = pd.concat(nxt).values
    return df
