"""Statistics of the study (paper/design.md, section 8): AUROC and average precision, a cluster bootstrap
over recordings or items with paired comparisons, and Holm's correction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from paper.study import game


def auroc(score, y) -> float:
    """Area under the ROC curve, the Mann-Whitney statistic with ties counted as one half. y is 1 for
    the positive class. Higher score means more likely positive."""
    s, y = np.asarray(score, np.float64), np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(score, y) -> float:
    """Average precision: the mean of the precision at the rank of every positive, ties broken by
    keeping tied items together (precision taken after the whole tied group)."""
    s, y = np.asarray(score, np.float64), np.asarray(y, bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(y)[last]
    k = np.arange(1, len(s) + 1)[last]
    new_pos = np.diff(np.r_[0, tp])
    return float(np.sum(new_pos * tp / k) / y.sum())


def cluster_bootstrap(df: pd.DataFrame, cluster: str, stat, n: int = 2000, seed: int = 0) -> np.ndarray:
    """stat(df) on n resamples of whole clusters with replacement. Returns the n values (NaN where a
    resample lacks a class)."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster, sort=True)}
    keys = list(groups)
    out = np.empty(n)
    for b in range(n):
        pick = rng.integers(len(keys), size=len(keys))
        out[b] = stat(pd.concat([groups[keys[i]] for i in pick], ignore_index=True))
    return out


def interval(values, level=0.95):
    v = np.asarray(values)[np.isfinite(values)]
    a = (1 - level) / 2
    return (float(np.quantile(v, a)), float(np.quantile(v, 1 - a))) if len(v) else (float("nan"), float("nan"))


def one_sided_p(diffs) -> float:
    """Bootstrap p-value for H0: the difference is at most 0, (1 + #{d <= 0}) / (1 + n)."""
    d = np.asarray(diffs)[np.isfinite(diffs)]
    return float((1 + np.sum(d <= 0)) / (1 + len(d)))


def holm(pvals: dict) -> dict:
    """Holm-adjusted p-values, monotone, capped at 1."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def add_game(df: pd.DataFrame, variants=None) -> pd.DataFrame:
    """Shapley values, interactions, leave-one-out rises and the total for each variant, from the S_
    columns rq1 writes, as columns <stat>_<variant>."""
    variants = variants or list(game.VARIANTS)
    cols = {}
    for v in variants:
        S = {T: df[f"S_{v}_{game.name(T)}"].to_numpy(np.float64) for T in game.COALITIONS}
        g = game.shapley(S)
        for k, x in g.items():
            cols[f"{k}_{v}"] = x
    return pd.concat([df, pd.DataFrame(cols, index=df.index)], axis=1)


def lean(df: pd.DataFrame, variant="primary") -> pd.Series:
    """'Largest source wins' on the leave-one-out rises, as 1.0.0 read it: the source with the largest
    rise, or none when no rise is positive. B counts only where the window has earlier text."""
    d = pd.DataFrame({k: df[f"d_{k}_{variant}"] for k in game.SOURCES})
    d.loc[~df["has_prompt"].astype(bool), "B"] = -np.inf
    best = d.idxmax(axis=1)
    return best.where(d.max(axis=1) > 0, "none")
