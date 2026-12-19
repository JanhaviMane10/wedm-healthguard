"""Step 1 - train the D2 cut-quality model (Ra, kerf, power, MRR)."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from wedm import quality_model as qmod

df = qmod.load_d2_data()
print(f"Loaded {len(df)} D2 experiments (Afridi et al. 2025)")
cv = qmod.loocv(df)
print("\nLOOCV results:\n", cv.round(3).to_string(index=False))
qm = qmod.fit_quality_model(df, cv)
print("\nChosen model per response:", qm.chosen)
conf = qmod.confirmation_check(qm)
print("\nOut-of-sample check vs paper's confirmation run (ON 5.5, OFF 10, SV 50, WT 9):")
print(conf.round(3).to_string(index=False))
qm.save()
qmod.save_cv_report(cv, conf, qm)
print("\nSaved models/quality_model.joblib and models/quality_model_report.json")
