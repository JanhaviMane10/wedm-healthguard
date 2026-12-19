"""Step 3 - train machine-life (RUL) and wire-break models with machine-held-out CV."""
import sys, warnings, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
import pandas as pd

from wedm import config
from wedm import health_models as hm

t0 = time.time()
df = pd.read_csv(config.DATA_SIM / "fleet_shift_logs.csv.gz")
feat = hm.build_features(df)

print(f"Features built in {time.time()-t0:.0f}s")

rul_metrics, oof = hm.cv_rul(feat)
print("\nRUL models (GroupKFold by machine, cutting hours):")
print(rul_metrics.round(2).to_string(index=False))

brk, bf, boof = hm.cv_break(feat)
print("\nWire-break risk model:", {k: round(v, 3) for k, v in brk.items()})

bt = hm.early_warning_backtest(oof)
print("\nPredictive-maintenance backtest on held-out machines:")
print(bt.to_string(index=False))

models = hm.fit_final(feat)
hm.save_models(models, {"rul_cv": rul_metrics.to_dict(orient="records"), "break_cv": brk,
                        "backtest": bt.to_dict(orient="records")})
for k, o in oof.items():
    o.to_csv(config.MODELS / f"oof_rul_{k}.csv.gz", index=False)
pd.DataFrame({"y": bf.y_break.values, "p": boof}).to_csv(config.MODELS / "oof_break.csv.gz", index=False)
print(f"\nSaved models/health_models.joblib  ({time.time()-t0:.0f}s total)")
