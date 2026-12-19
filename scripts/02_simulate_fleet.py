"""Step 2 - simulate 2 years of shift logs for a 24-machine wire EDM fleet."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from wedm import config
from wedm.quality_model import QualityModel
from wedm.simulator import simulate

qm = QualityModel.load()
df = simulate(qm)
config.DATA_SIM.mkdir(parents=True, exist_ok=True)
out = config.DATA_SIM / "fleet_shift_logs.csv.gz"
df.to_csv(out, index=False)
print(f"Rows: {len(df):,}  machines: {df.machine_id.nunique()}  saved -> {out.relative_to(config.ROOT)}")
print("\nFailures per component (whole fleet, 2 years):")
for k in config.COMPONENT_KEYS:
    n = df[f'fail_{k}'].sum()
    life = df.groupby('machine_id')['cut_hours'].sum().sum() / max(n, 1)
    print(f"  {k:20s} {n:5d} failures   mean life ~ {life:7.1f} cutting h")
print(f"\nWire breaks per cutting hour: {df.wire_breaks.sum() / df.cut_hours.sum():.3f}")
print(f"P(break next shift): {df.break_next_shift.mean():.3f}")
