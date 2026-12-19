"""NASA C-MAPSS turbofan run-to-failure data: download, verify, preprocess, window.

Standard benchmark protocol (so numbers are comparable with the literature):
  * piece-wise linear RUL target capped at 125 cycles
  * drop sensors that are constant in a sub-dataset
  * FD002/FD004 have 6 operating conditions -> z-normalise each sensor *per condition*
  * sliding windows of 30 cycles; the test score uses the LAST window of every test engine
    (shorter test engines are left-padded with their first reading)
  * metrics: RMSE and the asymmetric NASA scoring function (late predictions cost more)

Source: Saxena et al. 2008, "Damage propagation modeling for aircraft engine run-to-failure
simulation" (NASA Ames Prognostics Data Repository). Mirrors are tried in order and every
file is checked against a SHA-256 hash, so a bad mirror cannot silently change the data.
"""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "cmapss"
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
RUL_CAP = 125
WINDOW = 30

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

MIRRORS = [
    "https://raw.githubusercontent.com/ericlrf/rul/main/CMAPSSData/{name}",
    "https://huggingface.co/datasets/DeveloperMindset123/CMAPSS_Jet_Engine_Simulated_Data/resolve/main/{name}",
]
SHA256 = {
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
    "RUL_FD004.txt": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "test_FD004.txt": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "train_FD004.txt": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def download(raw_dir: Path = RAW_DIR, verbose: bool = True) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        dst = raw_dir / name
        if dst.exists() and _sha(dst) == digest:
            continue
        for m in MIRRORS:
            try:
                urllib.request.urlretrieve(m.format(name=name), dst)
                if _sha(dst) == digest:
                    if verbose:
                        print(f"  downloaded {name}")
                    break
            except Exception as e:  # noqa: BLE001 - try next mirror
                if verbose:
                    print(f"  mirror failed for {name}: {e}")
        else:
            raise RuntimeError(f"Could not download a verified copy of {name}. "
                               f"Download CMAPSSData.zip from NASA's Prognostics Data Repository "
                               f"and unzip the .txt files into {raw_dir}")
    return raw_dir


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLS)


def load_raw(subset: str, raw_dir: Path = RAW_DIR):
    download(raw_dir, verbose=False)
    tr = _read(raw_dir / f"train_{subset}.txt")
    te = _read(raw_dir / f"test_{subset}.txt")
    rul = pd.read_csv(raw_dir / f"RUL_{subset}.txt", header=None, names=["rul"]).rul.values
    tr["rul"] = tr.groupby("unit").cycle.transform("max") - tr.cycle
    last = te.groupby("unit").cycle.transform("max")
    te["rul"] = (last - te.cycle) + rul[te.unit.values - 1]
    return tr, te


@dataclass
class Prepared:
    subset: str
    features: list
    train: pd.DataFrame
    test: pd.DataFrame


def _op_condition(df: pd.DataFrame) -> np.ndarray:
    # 6 flight conditions in FD002/FD004 sit on a discrete grid; rounding recovers them exactly
    return ((df.op1.round(0) + 0.0).astype(int).astype(str) + "_" + (df.op2.round(2) + 0.0).astype(str) + "_"
            + df.op3.round(0).astype(int).astype(str)).values


def prepare(subset: str, raw_dir: Path = RAW_DIR) -> Prepared:
    tr, te = load_raw(subset, raw_dir)
    sensors = [f"s{i}" for i in range(1, 22)]
    multi = subset in ("FD002", "FD004")
    tr["cond"], te["cond"] = _op_condition(tr), _op_condition(te)
    if multi:
        stats = tr.groupby("cond")[sensors].agg(["mean", "std"])
        for df in (tr, te):
            for s in sensors:
                mu = df["cond"].map(stats[(s, "mean")])
                sd = df["cond"].map(stats[(s, "std")]).replace(0, np.nan)
                df[s] = ((df[s] - mu) / sd).fillna(0.0)
    # drop constant / two-level sensors (FD001 keeps the usual 14: s2-4, 7-9, 11-15, 17, 20, 21)
    keep = [s for s in sensors if tr[s].nunique() > 2 and tr[s].std() > 1e-6]
    if not multi:
        mu, sd = tr[keep].mean(), tr[keep].std()
        tr[keep] = (tr[keep] - mu) / sd
        te[keep] = (te[keep] - mu) / sd
    feats = list(keep)
    if multi:  # condition id as one-hot context
        conds = sorted(tr["cond"].unique())
        for i, c in enumerate(conds):
            tr[f"c{i}"] = (tr["cond"] == c).astype(float)
            te[f"c{i}"] = (te["cond"] == c).astype(float)
            feats.append(f"c{i}")
    tr["y"] = tr.rul.clip(upper=RUL_CAP)
    te["y"] = te.rul.clip(upper=RUL_CAP)
    return Prepared(subset, feats, tr, te)


def windows(df: pd.DataFrame, feats: list, window: int = WINDOW, last_only: bool = False):
    """Returns X [n, window, f], y [n], unit [n], cycle [n]. Short sequences are left-padded."""
    Xs, ys, us, cs = [], [], [], []
    for u, g in df.groupby("unit", sort=True):
        a = g[feats].values.astype(np.float32)
        y = g["y"].values.astype(np.float32)
        if len(a) < window:
            pad = np.repeat(a[:1], window - len(a), axis=0)
            a = np.vstack([pad, a])
            y = np.concatenate([np.repeat(y[:1], window - len(g)), y])
        ends = [len(a)] if last_only else range(window, len(a) + 1)
        for e in ends:
            Xs.append(a[e - window:e])
            ys.append(y[e - 1])
            us.append(u)
            cs.append(g["cycle"].values[min(e, len(g)) - 1] if len(g) >= window else g["cycle"].values[-1])
    return np.stack(Xs), np.array(ys, np.float32), np.array(us), np.array(cs)


def split_units(units: np.ndarray, frac_val: float = 0.2, seed: int = 0):
    rng = np.random.default_rng(seed)
    u = np.unique(units)
    rng.shuffle(u)
    n = max(1, int(len(u) * frac_val))
    return set(u[n:]), set(u[:n])


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def nasa_score(y, p):
    """Saxena et al. 2008: exp(-d/13)-1 if early (d<0), exp(d/10)-1 if late. Lower is better."""
    d = np.asarray(p) - np.asarray(y)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))
