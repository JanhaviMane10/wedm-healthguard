"""Split conformal prediction intervals for RUL (Javanmardi & Hullermeier, IJPHM 2023).

Mondrian (group-conditional) variant: residual quantiles are computed separately for
predicted-RUL bins, so intervals are narrower near failure, where accuracy matters most,
and wider far from failure, where the future is genuinely uncertain.
"""
from __future__ import annotations

import numpy as np

BINS = (0, 40, 80, np.inf)


def _q(res, alpha):
    n = len(res)
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return float(np.sort(res)[k - 1])


class MondrianConformal:
    def __init__(self, alpha: float = 0.1, bins=BINS):
        self.alpha, self.bins, self.q = alpha, bins, {}

    def _bin(self, pred):
        return np.digitize(pred, self.bins[1:-1])

    def fit(self, y_cal, p_cal):
        res = np.abs(np.asarray(y_cal) - np.asarray(p_cal))
        b = self._bin(np.asarray(p_cal))
        glob = _q(res, self.alpha)
        for i in range(len(self.bins) - 1):
            r = res[b == i]
            self.q[i] = _q(r, self.alpha) if len(r) >= 30 else glob
        return self

    def interval(self, p, lo_clip=0.0, hi_clip=None):
        p = np.asarray(p)
        w = np.array([self.q[i] for i in self._bin(p)])
        lo = np.clip(p - w, lo_clip, None)
        hi = p + w if hi_clip is None else np.clip(p + w, None, hi_clip)
        return lo, hi


def coverage(y, lo, hi) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)))
