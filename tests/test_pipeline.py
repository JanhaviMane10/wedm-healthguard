"""Fast sanity tests.  Run:  pytest -q   (needs `python run_pipeline.py` once for model files)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wedm import config  # noqa: E402
from wedm import quality_model as qmod  # noqa: E402
from wedm.features import break_feature_cols, build_features, health_feature_cols  # noqa: E402

HAVE_MODELS = (config.MODELS / "quality_model.joblib").exists() and (config.MODELS / "health_models.joblib").exists()
needs_models = pytest.mark.skipif(not HAVE_MODELS, reason="run `python run_pipeline.py` first")


def test_d2_dataset_matches_paper():
    d = qmod.load_d2_data()
    assert len(d) == 16
    assert set(qmod.FEATURES + qmod.TARGETS) <= set(d.columns)
    # spot-check two rows against Afridi et al. 2025, Table 5
    assert d.loc[d.exp == 4, "ra_um"].item() == pytest.approx(1.437)
    assert d.loc[d.exp == 9, "power_w"].item() == 3010


def test_no_label_leakage_in_features():
    for c in health_feature_cols() + break_feature_cols():
        assert not c.startswith(("_D_", "rul_", "fail_")), c
        assert c not in {"break_next_shift", "y_break"}


@needs_models
def test_quality_model_physics():
    qm = qmod.QualityModel.load()
    lo = qm.predict(pd.DataFrame([{"on_us": 2, "off_us": 13, "sv_v": 42, "wt_n": 10.5}])).iloc[0]
    hi = qm.predict(pd.DataFrame([{"on_us": 14, "off_us": 13, "sv_v": 42, "wt_n": 10.5}])).iloc[0]
    assert hi.ra_um > lo.ra_um and hi.mrr_mm3_s > lo.mrr_mm3_s   # more spark energy: rougher but faster


@needs_models
def test_short_simulation_and_advisor():
    from wedm.health_models import load_models
    from wedm.recommend import Advisor
    from wedm.simulator import simulate

    qm = qmod.QualityModel.load()
    df = simulate(qm, days=60, seed=7)
    assert len(df) == 60 * config.SHIFTS_PER_DAY * sum(m["count_sim"] for m in config.MACHINES.values())
    for k in config.COMPONENT_KEYS:
        r = df[f"rul_{k}"].dropna()
        assert (r >= -1e-6).all()
    feat = build_features(df)
    row = feat[feat.cut_hours > 0].iloc[-1]
    adv = Advisor(load_models(), qm)
    rep = adv.assess(row)
    assert set(rep.rul) == set(config.COMPONENT_KEYS)
    assert 0 <= rep.health_index <= 100
    job = dict(material="D2", thickness_mm=40.0, taper_cut=0, on_us=10, off_us=11, sv_v=38, wt_n=11)
    p = adv.break_risk(row, job)
    assert 0 <= p <= 1
    sug = adv.safer_settings(row, job, ra_max=3.2)
    assert sug is None or sug["suggested_risk"] <= p + 1e-9
