"""WEDM-HealthGuard dashboard.

Run:  streamlit run app/streamlit_app.py
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from wedm import config, health_models as hm
from wedm import quality_model as qmod
from wedm.recommend import Advisor
from wedm import copilot

st.set_page_config(page_title="WEDM-HealthGuard", page_icon="⚙️", layout="wide")

LABEL = {k: config.COMPONENTS[k]["label"] for k in config.COMPONENT_KEYS}
LOG_COLS = ["day", "shift", "machine_id", "machine_type", "material", "thickness_mm", "taper_cut", "on_us",
            "off_us", "sv_v", "wt_n", "cut_hours", "ambient_c", "water_temp_c", "power_w",
            "speed_nominal_mm_min", "speed_obs_mm_min", "speed_ratio", "conductivity_us_cm",
            "filter_dp_kgf_cm2", "qc_dim_dev_um", "short_ratio_pct", "wire_breaks", "cum_cut_hours",
            *[f"hrs_since_{k}" for k in config.COMPONENT_KEYS]]


@st.cache_resource
def load_advisor():
    missing = [p for p in ["quality_model.joblib", "health_models.joblib"] if not (config.MODELS / p).exists()]
    if missing:
        st.error(f"Models not found ({', '.join(missing)}). Run `python run_pipeline.py` first.")
        st.stop()
    return Advisor(hm.load_models(), qmod.QualityModel.load())


@st.cache_data
def load_demo_logs():
    return pd.read_csv(config.DATA_SIM / "fleet_shift_logs.csv.gz")


@st.cache_data
def featurize(df: pd.DataFrame) -> pd.DataFrame:
    return hm.build_features(df)


def prepare_uploaded(raw: pd.DataFrame) -> pd.DataFrame:
    """Fill the columns the shop may not log, from the quality model."""
    df = raw.copy()
    qm = advisor.qm
    if "power_w" not in df or df["power_w"].isna().any():
        df["power_w"] = qm.predict(df[qmod.FEATURES])["power_w"].values
    if "speed_ratio" not in df:
        df["speed_ratio"] = df["speed_obs_mm_min"] / df["speed_nominal_mm_min"]
    if "cum_cut_hours" not in df:
        df = df.sort_values(["machine_id", "day", "shift"])
        df["cum_cut_hours"] = df.groupby("machine_id")["cut_hours"].cumsum() - df["cut_hours"]
    return df


advisor = load_advisor()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ WEDM-HealthGuard")
st.sidebar.caption("Predictive maintenance + cut-quality advisor for wire EDM.\nBuilt for Ruturaj Wirecut, Kolhapur.")
source = st.sidebar.radio("Shift-log data", ["Demo fleet (simulated)", "Upload shop log (CSV)"])
if source.startswith("Upload"):
    up = st.sidebar.file_uploader("CSV in templates/shop_shift_log_template.csv format", type="csv")
    st.sidebar.download_button("Download blank template",
                               (ROOT / "templates" / "shop_shift_log_template.csv").read_bytes(),
                               "shop_shift_log_template.csv")
    if up is None:
        st.info("Upload a shift log to analyse your own machines, or switch to the demo fleet.")
        st.stop()
    logs = prepare_uploaded(pd.read_csv(up))
else:
    logs = load_demo_logs()[LOG_COLS]
feat = featurize(logs)
machines = sorted(feat.machine_id.unique())
mid = st.sidebar.selectbox("Machine", machines, index=min(2, len(machines) - 1))
mfeat = feat[(feat.machine_id == mid) & (feat.cut_hours > 0)]
max_i = len(mfeat) - 1
pos = st.sidebar.slider("Replay: shift number", 0, max_i, max_i if source.startswith("Upload") else min(400, max_i),
                        help="Move back in time to see how the predictions evolved.")
row = mfeat.iloc[pos]
st.sidebar.markdown(f"**{row.machine_type}**  \nDay {int(row.day)}, shift {int(row['shift'])}  \n"
                    f"Total cutting hours: {row.cum_cut_hours:,.0f}")

tab1, tab2, tab3, tab5, tab4 = st.tabs(["🩺 Machine health", "📈 Trends & drivers", "🧪 Plan a job",
                                        "🚀 Deep-learning benchmark", "ℹ️ About & data"])

# ---------------------------------------------------------------- tab 1
with tab1:
    rep = advisor.assess(row)
    st.subheader(f"{mid} - remaining life of wear parts")
    c0, *cols = st.columns(5)
    c0.metric("Health index", f"{rep.health_index:.0f} / 100",
              help="Average fraction of life left across the four wear parts.")
    for c, k in zip(cols, config.COMPONENT_KEYS):
        r = rep.rul[k]
        state = "🔴" if r <= config.RUL_CRIT_H[k] else ("🟠" if r <= config.RUL_WARN_H[k] else "🟢")
        c.metric(f"{state} {LABEL[k]}", f"{r:,.0f} h", help="Predicted cutting hours left")
        c.progress(float(min(r / config.COMPONENTS[k]["base_life_h"], 1.0)))
        c.caption(f"≈ {r / max(row.cut_hours, 4):.0f} shifts at current load")
    nxt = min(rep.rul, key=rep.rul.get)
    st.info(f"**Next maintenance:** {LABEL[nxt]} in about **{rep.rul[nxt]:.0f} cutting hours**.")

    st.markdown("#### Recommended actions")
    if rep.actions:
        act = pd.DataFrame(rep.actions)
        act["bundle_with_next_stop"] = act["bundle_with_next_stop"].map({True: "✅ same stop", False: ""})
        act = act.rename(columns={"priority": "Priority", "component": "Part", "due_in_cut_h": "Due in (cut h)",
                                  "action": "Action", "main_drivers": "Why (top factors)",
                                  "cost_if_fails_inr": "₹ if it fails", "cost_if_planned_inr": "₹ if planned",
                                  "bundle_with_next_stop": "Bundle"})
        st.dataframe(act, hide_index=True, width="stretch")
        save = sum(a["cost_if_fails_inr"] - a["cost_if_planned_inr"] for a in rep.actions)
        st.success(f"Acting on these before failure avoids about **₹{save:,.0f}** of unplanned downtime "
                   f"(at ₹{config.DOWNTIME_COST_INR_PER_H}/machine-hour - edit in config.py).")
    else:
        st.success("No maintenance due soon. All wear parts are above their warning thresholds.")

    st.markdown("#### Shift-handover note")
    if st.button("📝 Write handover note for the next shift"):
        note, src = copilot.handover_note(copilot.facts(mid, rep))
        st.info(note)
        st.caption("Written by an LLM grounded only in the model outputs above." if src == "llm" else
                   "Template note. Add ANTHROPIC_API_KEY to Streamlit secrets for an LLM-written note.")

    if source.startswith("Demo"):
        with st.expander("Check against simulator ground truth (demo only)"):
            demo = load_demo_logs()
            tr = demo[(demo.machine_id == mid) & (demo.day == row.day) & (demo["shift"] == row["shift"])].iloc[0]
            st.dataframe(pd.DataFrame({"Part": [LABEL[k] for k in config.COMPONENT_KEYS],
                                       "Predicted (h)": [round(rep.rul[k], 1) for k in config.COMPONENT_KEYS],
                                       "True (h)": [tr[f"rul_{k}"] for k in config.COMPONENT_KEYS]}),
                         hide_index=True)

# ---------------------------------------------------------------- tab 2
with tab2:
    hist = mfeat.iloc[max(0, pos - 120): pos + 1].copy()
    hist["t"] = np.arange(len(hist)) - len(hist) + 1
    sig = {"speed_ratio": "Cutting-speed ratio (1 = as new)", "conductivity_us_cm": "Water conductivity (µS/cm)",
           "filter_dp_kgf_cm2": "Filter pressure drop (kgf/cm²)", "qc_dim_dev_um": "QC deviation (µm)",
           "short_ratio_pct": "Short-circuit pulses (%)", "wire_breaks": "Wire breaks per shift"}
    st.subheader("Condition signals - last 120 cutting shifts")
    cc = st.columns(3)
    for i, (c, name) in enumerate(sig.items()):
        ch = alt.Chart(hist).mark_line(strokeWidth=2, color="#257de0").encode(
            x=alt.X("t:Q", title="Shifts ago"), y=alt.Y(f"{c}:Q", title=None, scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("t:Q", title="Shift"), alt.Tooltip(f"{c}:Q", title=name, format=".2f")]
        ).properties(title=name, height=170)
        cc[i % 3].altair_chart(ch, width="stretch")

    st.subheader("Why the model says so (SHAP - factors shortening life right now)")
    dc = st.columns(4)
    for c, k in zip(dc, config.COMPONENT_KEYS):
        c.markdown(f"**{LABEL[k]}**")
        d = rep.drivers.get(k, [])
        if not d:
            c.caption("No factor is shortening life noticeably.")
        for name, val, cur in d:
            c.markdown(f"- {name}: **{val:+.0f} h**  \n  <small>current value: {cur}</small>",
                       unsafe_allow_html=True)

# ---------------------------------------------------------------- tab 3
with tab3:
    st.subheader("Plan the next job on this machine")
    a, b = st.columns([1, 1.3])
    with a:
        mat = st.selectbox("Material", list(config.MATERIALS), index=0)
        thk = st.slider("Thickness (mm)", 5, 200, 40)
        length = st.number_input("Cut length (mm)", 10, 5000, 400, step=10)
        taper = st.checkbox("Taper cut")
        on = st.slider("Pulse-on time ON (µs)", *config.PARAM_BOUNDS["on_us"], 10.0, 0.5)
        off = st.slider("Pulse-off time OFF (µs)", *config.PARAM_BOUNDS["off_us"], 11.0, 0.5)
        sv = st.slider("Servo voltage SV (V)", *config.PARAM_BOUNDS["sv_v"], 38.0, 1.0)
        wt = st.slider("Wire tension WT (N)", *config.PARAM_BOUNDS["wt_n"], 11.0, 0.5)
        ra_target = st.number_input("Max acceptable Ra (µm)", 1.0, 4.0, 3.2, 0.1)
    job = dict(material=mat, thickness_mm=float(thk), taper_cut=int(taper), on_us=on, off_us=off, sv_v=sv, wt_n=wt)
    q, s = advisor.qm.predict(pd.DataFrame([job]), return_std=True)
    q, s = q.iloc[0], s.iloc[0]
    mf = config.MATERIALS[mat]["mrr_factor"]
    mrr = q.mrr_mm3_s * mf
    speed = mrr * 60 / (q.kerf_um / 1000 * thk)          # mm/min
    speed_now = speed * row.speed_ratio_mean6             # degraded by current machine condition
    hours = length / speed_now / 60
    job["cut_hours"] = min(hours, config.SHIFT_HOURS)
    risk = advisor.break_risk(row, job)
    with b:
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Ra", f"{q.ra_um:.2f} µm", f"± {1.96 * s.ra_um:.2f}", delta_color="off")
        m2.metric("Kerf", f"{q.kerf_um:.0f} µm")
        m3.metric("Discharge power", f"{q.power_w:,.0f} W")
        m4, m5, m6 = st.columns(3)
        m4.metric("MRR", f"{mrr:.3f} mm³/s")
        m5.metric("Cutting time", f"{hours:.1f} h",
                  help="Uses this machine's current speed ratio (worn contacts / filter slow it down).")
        m6.metric("Wire-break risk", f"{risk:.0%}")
        if mat != "D2":
            st.caption(f"Model trained on D2; {mat} removal rate scaled by ×{mf} (assumption in config.py).")
        if q.ra_um > ra_target:
            st.warning(f"Predicted Ra {q.ra_um:.2f} µm exceeds your target {ra_target} µm.")
        if risk >= config.BREAK_RISK_WARN or q.ra_um > ra_target:
            with st.spinner("Searching safer settings..."):
                sug = advisor.safer_settings(row, job, ra_max=ra_target)
            if sug:
                st.markdown("##### Suggested settings")
                st.table(pd.DataFrame({
                    "": ["ON (µs)", "OFF (µs)", "SV (V)", "WT (N)", "Wire-break risk", "Ra (µm)", "MRR change"],
                    "Current": [on, off, sv, wt, f"{risk:.0%}", f"{q.ra_um:.2f}", "-"],
                    "Suggested": [*sug["suggested"].values(), f"{sug['suggested_risk']:.0%}",
                                  f"{sug['suggested_ra_um']:.2f}", f"{sug['mrr_change_pct']:+.0f}%"]}).astype(str))
            else:
                st.error("No setting in the validated window meets this Ra target.")
        else:
            st.success("Settings look safe for this machine's current condition.")
        drv = advisor.break_drivers(row, job)
        if drv:
            st.caption("Biggest contributors to break risk: " + ", ".join(d[0] for d in drv))

    st.markdown("##### Finish vs speed trade-off on D2 (all settings inside the tested window)")
    grid = qmod.settings_grid({"on_us": 1.0, "off_us": 1.0, "sv_v": 2.5, "wt_n": 1.0})
    pg = pd.concat([grid, advisor.qm.predict(grid)], axis=1)
    pf = qmod.pareto_front(pg)
    base = alt.Chart(pg).mark_circle(size=14, color="#c8c8c8").encode(
        x=alt.X("ra_um:Q", title="Ra (µm)", scale=alt.Scale(zero=False)),
        y=alt.Y("mrr_mm3_s:Q", title="MRR (mm³/s)"),
        tooltip=["on_us", "off_us", "sv_v", "wt_n", alt.Tooltip("ra_um", format=".2f"),
                 alt.Tooltip("mrr_mm3_s", format=".3f")])
    front = alt.Chart(pf).mark_line(color="#257de0", strokeWidth=2.5).encode(x="ra_um:Q", y="mrr_mm3_s:Q")
    me = alt.Chart(pd.DataFrame([{"ra_um": q.ra_um, "mrr_mm3_s": q.mrr_mm3_s}])).mark_point(
        size=160, color="#f47230", filled=True).encode(x="ra_um:Q", y="mrr_mm3_s:Q")
    st.altair_chart((base + front + me).properties(height=320), width="stretch")
    st.caption("Orange = your current settings. Blue = best MRR for each Ra. Hover grey points for settings.")

# ---------------------------------------------------------------- tab 5
with tab5:
    R = ROOT / "results" / "cmapss"
    st.subheader("Does deep learning beat a strong baseline? NASA C-MAPSS turbofan benchmark")
    st.caption("Real run-to-failure data from NASA (Saxena et al. 2008). Same splits for every model; tuned on "
               "validation engines only; scored on the official test sets (RMSE on the last cycle, RUL capped at 125).")
    if not (R / "summary.csv").exists():
        st.warning("No benchmark results yet. Run `scripts/05_cmapss_benchmark.py` (GPU guide in docs/GPU_RUN_GUIDE.md).")
    else:
        import json as _json
        meta = _json.loads((R / "run_meta.json").read_text())
        if meta.get("profile") != "full":
            st.warning("These are SMOKE-TEST results (a few epochs on CPU). Run the full GPU benchmark for final numbers.")
        summ = pd.read_csv(R / "summary.csv")
        nice = {"lgbm": "LightGBM", "lstm": "LSTM", "tcn": "TCN", "transformer": "Transformer",
                "deep_ensemble": "Deep ensemble", "blend_all": "Blend (all models)"}
        tbl = summ.assign(model=summ.model.map(nice)).pivot(index="model", columns="subset", values="rmse_mean")
        lit = pd.read_csv(R / "literature.csv").set_index("method")[[c for c in tbl.columns]]
        lit.index = [f"Published: {i}" for i in lit.index]
        st.markdown("**Test RMSE (cycles, lower is better)**")
        st.dataframe(pd.concat([tbl, lit]).round(2), width="stretch")
        c1, c2 = st.columns([1, 2])
        sub = c1.selectbox("Sub-dataset", sorted(summ.subset.unique()))
        cov = summ[(summ.subset == sub) & summ.pi90_coverage.notna()].tail(1)
        if len(cov):
            c1.metric("90% interval coverage (test)", f"{cov.pi90_coverage.iloc[0]:.0%}",
                      help="Split conformal prediction; target is 90%.")
            c1.metric("Mean interval width", f"{cov.pi90_mean_width.iloc[0]:.0f} cycles")
        traj = pd.read_csv(R / f"test_trajectories_{sub}.csv.gz")
        units = sorted(traj.unit.unique())
        u = c1.selectbox("Test engine", units, index=len(units) // 2)
        g = traj[traj.unit == u]
        band = alt.Chart(g).mark_area(opacity=0.2, color="#00b894").encode(x="cycle:Q", y="lo90:Q", y2="hi90:Q")
        line = alt.Chart(g).mark_line(color="#00b894", strokeWidth=2).encode(
            x=alt.X("cycle:Q", title="Cycle"), y=alt.Y("pred:Q", title="Remaining useful life (cycles)"),
            tooltip=[alt.Tooltip("cycle:Q"), alt.Tooltip("pred:Q", format=".0f", title="predicted"),
                     alt.Tooltip("lo90:Q", format=".0f"), alt.Tooltip("hi90:Q", format=".0f"),
                     alt.Tooltip("y_true:Q", format=".0f", title="true")])
        true = alt.Chart(g).mark_line(color="#191919", strokeDash=[5, 4]).encode(x="cycle:Q", y="y_true:Q")
        c2.altair_chart((band + line + true).properties(height=330, title=f"{sub} engine {u}: predicted vs "
                                                        f"true RUL with 90% band"), width="stretch")
        wd = ROOT / "results" / "wedm_deep" / "mae_by_component.csv"
        if wd.exists():
            st.markdown("**Same deep models on the wire EDM fleet (test MAE in cutting hours, held-out machines)**")
            st.dataframe(pd.read_csv(wd, index_col=0).round(1), width="stretch")

# ---------------------------------------------------------------- tab 4
with tab4:
    st.markdown((ROOT / "docs" / "APP_ABOUT.md").read_text())
    imgs = sorted(config.FIGURES.glob("*.png"))
    if imgs:
        st.markdown("#### Validation figures")
        cols = st.columns(2)
        for i, p in enumerate(imgs):
            cols[i % 2].image(str(p), width="stretch")
