"""Sequence models for remaining-useful-life regression (PyTorch).

All models map a window [batch, time, features] -> one RUL value per output head.
`out_dim > 1` is used for the wire EDM fleet (4 wear parts predicted jointly).
"""
from __future__ import annotations

import math

import torch
from torch import nn


class LSTMRegressor(nn.Module):
    def __init__(self, n_feat, hidden=64, layers=2, dropout=0.2, out_dim=1):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h[:, -1])


class _TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, k, dilation, dropout):
        super().__init__()
        self.pad = (k - 1) * dilation                 # causal: only look backwards in time
        self.conv1 = nn.utils.parametrizations.weight_norm(nn.Conv1d(c_in, c_out, k, dilation=dilation))
        self.conv2 = nn.utils.parametrizations.weight_norm(nn.Conv1d(c_out, c_out, k, dilation=dilation))
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        y = self.drop(torch.relu(self.conv1(nn.functional.pad(x, (self.pad, 0)))))
        y = self.drop(torch.relu(self.conv2(nn.functional.pad(y, (self.pad, 0)))))
        return torch.relu(y + self.res(x))


class TCNRegressor(nn.Module):
    """Temporal convolutional network (Bai et al. 2018): dilated causal convolutions."""

    def __init__(self, n_feat, channels=64, levels=4, kernel=3, dropout=0.2, out_dim=1):
        super().__init__()
        blocks, c = [], n_feat
        for i in range(levels):
            blocks.append(_TCNBlock(c, channels, kernel, 2 ** i, dropout))
            c = channels
        self.net = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(channels, channels), nn.ReLU(), nn.Linear(channels, out_dim))

    def forward(self, x):
        y = self.net(x.transpose(1, 2))               # [B, C, T]
        return self.head(y[:, :, -1])


class TransformerRegressor(nn.Module):
    """Encoder-only Transformer with learned positions; pools mean + last token."""

    def __init__(self, n_feat, d_model=64, heads=4, layers=3, ff=128, dropout=0.1, max_len=128, out_dim=1):
        super().__init__()
        self.inp = nn.Linear(n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True,
                                         activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(2 * d_model)
        self.head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d_model, out_dim))

    def forward(self, x):
        z = self.inp(x) * math.sqrt(self.inp.out_features) + self.pos[:, : x.size(1)]
        z = self.enc(z)
        return self.head(self.norm(torch.cat([z.mean(1), z[:, -1]], dim=-1)))


SIZES = {
    # "smoke" = quick CPU check, "full" = GPU benchmark run
    "smoke": {"lstm": dict(hidden=32, layers=1), "tcn": dict(channels=32, levels=3),
              "transformer": dict(d_model=32, heads=2, layers=1, ff=64)},
    "full": {"lstm": dict(hidden=96, layers=2, dropout=0.25), "tcn": dict(channels=64, levels=4, dropout=0.25),
             "transformer": dict(d_model=64, heads=4, layers=2, ff=128, dropout=0.25)},
}


def build(name: str, n_feat: int, profile: str = "full", out_dim: int = 1, overrides: dict | None = None) -> nn.Module:
    """overrides: architecture hyper-parameters found by Optuna (scripts/06_tune_hyperparams.py)."""
    cls = {"lstm": LSTMRegressor, "tcn": TCNRegressor, "transformer": TransformerRegressor}[name]
    kw = dict(SIZES[profile][name])
    kw.update(overrides or {})
    return cls(n_feat, out_dim=out_dim, **kw)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
