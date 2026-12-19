"""Central configuration for WEDM-HealthGuard.

Every number below is either taken from a cited source or marked ASSUMPTION.
Assumptions are deliberately collected here so the shop can replace them with
its own values (e.g. from Mitsubishi / Fanuc maintenance logs) without touching
model code.

Sources (see docs/METHODOLOGY.md for full references):
  [AFR25]  Afridi et al. 2025, Int. J. Precis. Eng. Manuf., doi:10.1007/s12541-024-01203-4
           (D2 steel, L16, ON/OFF/SV/WT -> Ra, kerf, power, MRR)
  [MMS]    Modern Machine Shop, "Buying a Wire EDM, Part 4": power contacts indexed
           every 50-100 h of cutting time.
  [WSM]    WSM Technology, Mitsubishi wire EDM troubleshooting: contacts inspect every
           80-100 h; filters 100-1000 h depending on material (aluminium shortens
           filter life); diamond guides inspect every 2000 h.
  [EDMZAP] edmzap.com stocking guide: filters / DI resin ~every 500 h; resin swapped
           when conductivity rises.
  [CNCI]   cncedmmachine.in: worn contacts reduce machining speed; low fluid or wrong
           resistivity breaks wire; clean filter extends resin life.
  [ABH]    Abhilash & Chakradhar (IIT Palakkad), wire-breakage prediction from pulse-on,
           pulse-off, servo voltage and wire feed; failures arise when settings are
           not maintained.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_SIM = ROOT / "data" / "simulated"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"

SEED = 42

# ---------------------------------------------------------------------------
# Machines at Ruturaj Wirecut (ruturajwirecut.com/infrastructure)
# Base-life multipliers are ASSUMPTIONS (no public brand-specific data);
# set them from the shop's own replacement history.
# ---------------------------------------------------------------------------
MACHINES = {
    "Mitsubishi MV1200S": {"z_travel_mm": 215, "life_mult": 1.00, "count_sim": 8},
    "Mitsubishi MV2400S": {"z_travel_mm": 215, "life_mult": 1.05, "count_sim": 8},
    "Fanuc Robocut":      {"z_travel_mm": 180, "life_mult": 0.95, "count_sim": 8},
}

# ---------------------------------------------------------------------------
# Process window = experimental range of [AFR25]; the quality model is only
# trusted inside it.
# ---------------------------------------------------------------------------
PARAM_BOUNDS = {
    "on_us": (2.0, 14.0),
    "off_us": (10.0, 16.0),
    "sv_v": (35.0, 50.0),
    "wt_n": (9.0, 12.0),
}

# Materials typical of a press-tool / jig & fixture shop (ASSUMPTION on mix).
# mrr_factor: relative removal rate vs D2 (ASSUMPTION, physically: lower melting
#   point / higher conductivity -> faster, carbide slower).
# debris_factor: filter loading per mm^3 removed (aluminium high per [WSM]).
MATERIALS = {
    "D2":        {"p": 0.32, "mrr_factor": 1.00, "debris_factor": 1.0},
    "D3/HCHCr":  {"p": 0.14, "mrr_factor": 0.95, "debris_factor": 1.0},
    "OHNS":      {"p": 0.10, "mrr_factor": 1.05, "debris_factor": 1.0},
    "EN31":      {"p": 0.10, "mrr_factor": 1.10, "debris_factor": 1.0},
    "Mild steel":{"p": 0.16, "mrr_factor": 1.20, "debris_factor": 1.1},
    "Aluminium": {"p": 0.10, "mrr_factor": 2.00, "debris_factor": 2.5},
    "Carbide":   {"p": 0.08, "mrr_factor": 0.45, "debris_factor": 1.3},
}

# ---------------------------------------------------------------------------
# Consumables / wear parts. base_life_h = cutting hours to end of life at
# reference stress.
# ---------------------------------------------------------------------------
COMPONENTS = {
    "power_feed_contact": {
        "label": "Power-feed contacts",
        "base_life_h": 90.0,       # [MMS] 50-100 h, [WSM] 80-100 h
        "downtime_h": 3.0,         # ASSUMPTION
        "part_cost_inr": 3500,     # ASSUMPTION
    },
    "filter": {
        "label": "Dielectric filter",
        "base_life_h": 500.0,      # [EDMZAP] ~500 h; [WSM] 100-1000 h
        "downtime_h": 4.0,
        "part_cost_inr": 6000,
    },
    "di_resin": {
        "label": "DI resin",
        "base_life_h": 600.0,      # [EDMZAP] ~500 h; slightly longer with clean filter [CNCI]
        "downtime_h": 5.0,
        "part_cost_inr": 12000,
    },
    "wire_guide": {
        "label": "Diamond wire guides",
        "base_life_h": 2400.0,     # [WSM] inspect every 2000 h
        "downtime_h": 10.0,
        "part_cost_inr": 18000,
    },
}
COMPONENT_KEYS = list(COMPONENTS)

DOWNTIME_COST_INR_PER_H = 900       # ASSUMPTION: lost machine-hour rate
WIRE_BREAK_COST_INR = 250           # ASSUMPTION: rethread + scrap risk per break

# Simulation horizon
SIM_DAYS = 730
SHIFTS_PER_DAY = 2
SHIFT_HOURS = 8.0

# Thresholds used by the recommendation engine
RUL_WARN_H = {"power_feed_contact": 25, "filter": 80, "di_resin": 80, "wire_guide": 250}
RUL_CRIT_H = {"power_feed_contact": 10, "filter": 30, "di_resin": 30, "wire_guide": 100}
BREAK_RISK_WARN = 0.35
