"""Tables from the committed score files, never typed by hand (paper/design.md, section 8).

rq1: per model and class (invented, loop, copy against spoken words), the AUROC and average precision of
every score with cluster-bootstrap 95 % intervals over recordings, the paired difference of each score
against each baseline, the "largest source wins" counts, and the same AUROCs under every operator variant.

Usage: python -m paper.study.tables rq1 <split> [--boot 2000]
Writes paper/results/rq1/<split>/tables.json and tables.md.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from paper.study import game, stats
from paper.study.common import RESULTS, SEEDS, WHISPERS, write_json

CLASSES = ("invented", "loop", "copy")
BASELINES = {
    "surprisal": lambda d, v: d[f"S_{v}_ABC"],
    "entropy": lambda d, v: d["entropy"],
    "neg_avg_logprob": lambda d, v: -d["avg_logprob"],
    "no_speech_prob": lambda d, v: d["no_speech_prob"],
    "compression_ratio": lambda d, v: d["compression_ratio"],
}
SOURCE_SCORES = {
    "neg_phi_A": lambda d, v: -d[f"phi_A_{v}"],
    "neg_d_A": lambda d, v: -d[f"d_A_{v}"],
    "phi_B": lambda d, v: d[f"phi_B_{v}"],
    "phi_C": lambda d, v: d[f"phi_C_{v}"],
    "neg_I_AC": lambda d, v: -d[f"I_AC_{v}"],
    "neg_total": lambda d, v: -d[f"total_{v}"],
}


def load(split, model):
    name = model.split("/")[-1]
    d = pd.read_csv(RESULTS / "rq1" / split / f"scores__{name}.csv.gz")
    return stats.add_game(d)


def _fast_boot(groups, y, scores, n, seed):
    """AUROC of each score on n cluster resamples. groups: cluster label per row."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(groups)
    rows_of = [np.where(codes == i)[0] for i in range(len(uniq))]
    out = {k: np.empty(n) for k in scores}
    for b in range(n):
        idx = np.concatenate([rows_of[i] for i in rng.integers(len(rows_of), size=len(rows_of))])
        for k, s in scores.items():
            out[k][b] = stats.auroc(s[idx], y[idx])
    return out


def rq1(split, n_boot=2000):
    result, lines = {}, [f"# RQ1 tables, {split} split", ""]
    for model in WHISPERS:
        name = model.split("/")[-1]
        try:
            d = load(split, model)
        except FileNotFoundError:
            continue
        mres = dict(n_words=int(len(d)), n_recordings=int(d.recording.nunique()), classes={}, lean={}, sensitivity={})
        leans = stats.lean(d)
        for cls in ("spoken",) + CLASSES:
            sel = d.cls == cls
            mres["lean"][cls] = {k: int(((leans == k) & sel).sum()) for k in ("A", "B", "C", "none")}
        lines += [f"## {name}", "", f"{len(d)} scored words from {d.recording.nunique()} recordings.", ""]
        for cls in CLASSES:
            sub = d[d.cls.isin(["spoken", cls])].reset_index(drop=True)
            y = (sub.cls == cls).to_numpy()
            n_pos_rec = int(sub[y].recording.nunique())
            entry = dict(n_positive=int(y.sum()), n_spoken=int((~y).sum()), n_recordings_with=n_pos_rec, scores={})
            if y.sum() == 0:
                mres["classes"][cls] = entry
                continue
            scores = {k: f(sub, "primary").to_numpy(np.float64) for k, f in {**BASELINES, **SOURCE_SCORES}.items()}
            boot = _fast_boot(sub.recording.to_numpy(), y, scores, n_boot, SEEDS["bootstrap"])
            for k, s in scores.items():
                entry["scores"][k] = dict(auroc=stats.auroc(s, y), auroc_ci=stats.interval(boot[k]), ap=stats.average_precision(s, y),
                                          minus={b: dict(diff=stats.auroc(s, y) - stats.auroc(scores[b], y),
                                                         ci=stats.interval(boot[k] - boot[b]), p=stats.one_sided_p(boot[k] - boot[b]))
                                                 for b in BASELINES if b != k})
            mres["classes"][cls] = entry
            lines += [f"### {cls} against spoken ({entry['n_positive']} words in {n_pos_rec} recordings, {entry['n_spoken']} spoken)", "",
                      "| score | AUROC [95 % CI] | AP |", "|---|---|---|"]
            for k, e in entry["scores"].items():
                lines.append(f"| {k} | {e['auroc']:.3f} [{e['auroc_ci'][0]:.3f}, {e['auroc_ci'][1]:.3f}] | {e['ap']:.3f} |")
            lines.append("")
            sens = {}
            for v in game.VARIANTS:
                sens[v] = {k: stats.auroc(f(sub, v).to_numpy(np.float64), y) for k, f in SOURCE_SCORES.items()}
            mres["sensitivity"][cls] = sens
            lines += ["| operator variant | " + " | ".join(SOURCE_SCORES) + " |", "|---|" + "---|" * len(SOURCE_SCORES)]
            for v, row in sens.items():
                lines.append(f"| {v} | " + " | ".join(f"{row[k]:.3f}" for k in SOURCE_SCORES) + " |")
            lines.append("")
        lines += ["Largest source wins (leave-one-out, primary operators):", "", "| class | A | B | C | none |", "|---|---|---|---|---|"]
        for cls, c in mres["lean"].items():
            lines.append(f"| {cls} | {c['A']} | {c['B']} | {c['C']} | {c['none']} |")
        lines.append("")
        result[name] = mres
    out = RESULTS / "rq1" / split
    write_json(out / "tables.json", dict(split=split, n_boot=n_boot, seed=SEEDS["bootstrap"], models=result))
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["rq1"])
    ap.add_argument("split")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rq1(a.split, a.boot)
