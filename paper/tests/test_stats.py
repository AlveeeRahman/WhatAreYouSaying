"""The statistics against independent references: scikit-learn's AUROC and average precision where it
is installed, a hand-checked Holm example, and a reproducible cluster bootstrap."""
import numpy as np
import pandas as pd
import pytest

from paper.study import game, stats


def test_auroc_and_average_precision_match_scikit_learn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = rng.integers(0, 2, 200)
        s = np.round(rng.normal(size=200) + y * 0.7, 1)
        assert stats.auroc(s, y) == pytest.approx(sk.roc_auc_score(y, s))
        assert stats.average_precision(s, y) == pytest.approx(sk.average_precision_score(y, s))


def test_auroc_by_hand_and_holm_by_hand():
    assert stats.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_cluster_bootstrap_is_reproducible_and_resamples_whole_clusters():
    df = pd.DataFrame(dict(rec=np.repeat(["r1", "r2", "r3"], [2, 3, 4]), x=np.arange(9.0)))
    a = stats.cluster_bootstrap(df, "rec", lambda d: len(d), n=50, seed=3)
    b = stats.cluster_bootstrap(df, "rec", lambda d: len(d), n=50, seed=3)
    assert np.array_equal(a, b) and set(a) <= {s for s in range(6, 13)}


def test_add_game_and_lean():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({f"S_primary_{game.name(T)}": rng.normal(5, 1, 6) for T in game.COALITIONS})
    df["has_prompt"] = [True, True, True, False, False, False]
    out = stats.add_game(df, ["primary"])
    total = out[[f"phi_{i}_primary" for i in game.SOURCES]].sum(axis=1)
    assert np.allclose(total, out["total_primary"])
    leans = stats.lean(out)
    assert set(leans) <= {"A", "B", "C", "none"} and not (leans[~df["has_prompt"]] == "B").any()
