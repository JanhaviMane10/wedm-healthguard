"""Generic training loop: AdamW + cosine LR, early stopping, AMP on GPU, masked loss."""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _loader(X, y, bs, shuffle):
    ds = TensorDataset(torch.as_tensor(X), torch.as_tensor(y))
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=False,
                      pin_memory=torch.cuda.is_available(), num_workers=0)


def masked_mse(pred, target):
    """MSE that ignores NaN targets (censored labels in the wire EDM fleet)."""
    m = ~torch.isnan(target)
    return ((pred[m] - target[m]) ** 2).mean()


def fit(model: nn.Module, Xtr, ytr, Xva, yva, *, scale: float, epochs=60, batch=256, lr=1e-3,
        weight_decay=1e-2, patience=10, noise_std=0.05, device="auto", verbose=False, epoch_callback=None):
    """Targets are divided by `scale` for stable optimisation. Returns (best model, history).

    noise_std: Gaussian jitter added to (standardised) inputs during training - a cheap
    augmentation that reduces over-fitting on the small C-MAPSS training sets.
    epoch_callback(epoch, val_rmse): used by Optuna to prune bad trials early."""
    dev = pick_device(device) if isinstance(device, str) else device
    model = model.to(dev)
    ytr2 = (ytr / scale).astype(np.float32).reshape(len(ytr), -1)
    yva2 = (yva / scale).astype(np.float32).reshape(len(yva), -1)
    tl, vl = _loader(Xtr, ytr2, batch, True), _loader(Xva, yva2, 1024, False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * len(tl)),
                                                pct_start=0.15)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for xb, yb in tl:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            if noise_std > 0:
                xb = xb + noise_std * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                loss = masked_mse(model(xb).float(), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        va = evaluate_loss(model, vl, dev)
        rm = float(np.sqrt(va)) * scale
        hist.append({"epoch": ep + 1, "train_rmse": float(np.sqrt(tot / n)) * scale, "val_rmse": rm,
                     "sec": time.time() - t0})
        if verbose:
            print(f"    ep {ep + 1:3d}  train {hist[-1]['train_rmse']:.2f}  val {rm:.2f}  ({hist[-1]['sec']:.1f}s)")
        if epoch_callback is not None:
            epoch_callback(ep, rm)
        if rm < best - 1e-4:
            best, best_state, bad = rm, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def evaluate_loss(model, loader, dev):
    model.eval()
    tot, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(dev), yb.to(dev)
        m = ~torch.isnan(yb)
        tot += masked_mse(model(xb).float(), yb).item() * m.sum().item()
        n += m.sum().item()
    return tot / max(n, 1)


@torch.no_grad()
def predict(model, X, scale: float, batch=2048, device="auto"):
    dev = next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(model(torch.as_tensor(X[i:i + batch]).to(dev)).float().cpu().numpy())
    p = np.concatenate(out) * scale
    return p.squeeze(-1) if p.shape[-1] == 1 else p
