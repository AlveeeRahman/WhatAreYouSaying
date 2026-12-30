import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/ayl"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))

import lie_study as L


def toy(n_groups=30, per=4, signal=0.0, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), per)
    y = (rng.random(n_groups) < 0.5).astype(int)[g]
    y[: per * 2] = [0, 1] * per
    X = rng.standard_normal((len(g), 5)) + signal * y[:, None]
    return X, y, g.astype(str)


def test_folds_keep_cases_whole():
    from sklearn.model_selection import StratifiedGroupKFold

    X, y, g = toy()
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=L.FOLD_SEED).split(X, y, g):
        assert not set(g[tr]) & set(g[te])


def test_signal_is_found_and_noise_is_not():
    X, y, g = toy(signal=1.5)
    rng = np.random.default_rng(1)
    s = L.summarise(y, L.oof(X, y, g), g, rng)
    assert s["auroc"] > 0.8 and s["lower_one_sided_95"] > 0.5
    X0, y0, g0 = toy(signal=0.0, seed=3)
    s0 = L.summarise(y0, L.oof(X0, y0, g0), g0, rng)
    assert s0["ci95"][0] < 0.5 < s0["ci95"][1] or abs(s0["auroc"] - 0.5) < 0.2


def test_permutation_and_paired_tests():
    X, y, g = toy(signal=1.5)
    rng = np.random.default_rng(2)
    p1 = L.oof(X, y, g)
    p0 = L.oof(np.random.default_rng(5).standard_normal(X.shape), y, g)
    d = L.paired(y, p1, p0, g, rng)
    assert d["diff"] > 0 and d["p_one_sided"] < 0.05
    t = L.perm_test(y, lambda yy: L.auroc(yy, p1), L.auroc(y, p1), rng, n=200)
    assert t["p"] < 0.05 and abs(t["null_mean"] - 0.5) < 0.05


def test_windows_cover_the_clip():
    x = np.zeros(int(20.3 * L.SR), np.float32)
    W, valid, starts = L.windows(x)
    assert W.shape[1] == L.WIN and starts[-1] + L.WIN >= len(x)
    short = np.zeros(3 * L.SR, np.float32)
    W2, v2, s2 = L.windows(short)
    assert W2.shape == (1, L.WIN) and v2 == [3 * L.SR // L.FRAME]
