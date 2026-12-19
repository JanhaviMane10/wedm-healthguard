"""Tests for the deep-learning benchmark package."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
from rulbench import data as D  # noqa: E402
from rulbench.conformal import MondrianConformal, coverage  # noqa: E402
from rulbench.models import build  # noqa: E402
from rulbench.trainer import fit, predict  # noqa: E402


def test_nasa_score_is_asymmetric():
    # predicting 10 cycles too late must cost more than 10 cycles too early
    assert D.nasa_score([50], [60]) > D.nasa_score([50], [40]) > 0
    assert D.nasa_score([50], [50]) == 0


@pytest.mark.parametrize("name", ["lstm", "tcn", "transformer"])
def test_models_forward_shapes(name):
    x = torch.randn(8, D.WINDOW, 14)
    assert build(name, 14, "smoke")(x).shape == (8, 1)
    assert build(name, 14, "smoke", out_dim=4)(x).shape == (8, 4)


def test_tcn_is_causal():
    """Changing the last time step must not change outputs computed only from earlier steps."""
    m = build("tcn", 5, "smoke").eval()
    x = torch.randn(1, 20, 5)
    y1 = m.net(x.transpose(1, 2))[:, :, :-1]
    x2 = x.clone()
    x2[:, -1] += 10
    y2 = m.net(x2.transpose(1, 2))[:, :, :-1]
    assert torch.allclose(y1, y2, atol=1e-6)


def test_conformal_reaches_target_coverage():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 125, 6000)
    p = y + rng.normal(0, 10, 6000)
    cp = MondrianConformal(alpha=0.1).fit(y[:3000], p[:3000])
    lo, hi = cp.interval(p[3000:])
    assert 0.87 <= coverage(y[3000:], lo, hi) <= 0.93


def test_training_reduces_error_on_toy_problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 10, 3)).astype(np.float32)
    y = (50 + 20 * X[:, -1, 0]).astype(np.float32)
    net = build("lstm", 3, "smoke")
    base = D.rmse(y[500:], np.full(100, y[:500].mean()))
    net, _ = fit(net, X[:500], y[:500], X[500:], y[500:], scale=100, epochs=40, lr=5e-3, patience=40,
                 noise_std=0.0, device="cpu")
    assert D.rmse(y[500:], predict(net, X[500:], 100)) < 0.5 * base


@pytest.mark.skipif(not (D.RAW_DIR / "train_FD001.txt").exists(), reason="C-MAPSS not downloaded")
def test_cmapss_fd001_protocol():
    P = D.prepare("FD001")
    assert len([f for f in P.features if f.startswith("s")]) == 14        # standard 14 sensors
    Xte, yte, ute, _ = D.windows(P.test, P.features, last_only=True)
    assert Xte.shape == (100, D.WINDOW, 14) and len(np.unique(ute)) == 100
    assert yte.max() <= D.RUL_CAP
    # windows never mix two engines
    X, y, u, c = D.windows(P.train, P.features)
    assert len(X) == sum(max(0, n - D.WINDOW + 1) for n in P.train.groupby("unit").size())
