"""Tables from the committed score files, never typed by hand (paper/design.md, section 8).

rq1: per model and class (invented, loop, copy against spoken words), the AUROC and average precision of
every score with cluster-bootstrap 95 % intervals over recordings, the paired difference of each score
against each baseline, the "largest source wins" counts, and the same AUROCs under every operator variant.

Usage: python -m paper.study.tables rq1 <split> [--boot 2000]
Writes paper/results/rq1/<split>/tables.json and tables.md.
"""
from __future__ import annotations

import argparse
import json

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


def _fast_boot(groups, y, scores, n, seed, ap=False):
    """AUROC of each score on n cluster resamples, and with ap=True also its average precision on the same
    resamples, returned as a second dict. groups: cluster label per row. The resamples do not depend on ap."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(groups)
    rows_of = [np.where(codes == i)[0] for i in range(len(uniq))]
    out = {k: np.empty(n) for k in scores}
    out_ap = {k: np.empty(n) for k in scores}
    for b in range(n):
        idx = np.concatenate([rows_of[i] for i in rng.integers(len(rows_of), size=len(rows_of))])
        for k, s in scores.items():
            out[k][b] = stats.auroc(s[idx], y[idx])
            if ap:
                out_ap[k][b] = stats.average_precision(s[idx], y[idx])
    return (out, out_ap) if ap else out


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
            boot, boot_ap = _fast_boot(sub.recording.to_numpy(), y, scores, n_boot, SEEDS["bootstrap"], ap=True)
            for k, s in scores.items():
                entry["scores"][k] = dict(auroc=stats.auroc(s, y), auroc_ci=stats.interval(boot[k]), ap=stats.average_precision(s, y),
                                          ap_ci=stats.interval(boot_ap[k]),
                                          minus={b: dict(diff=stats.auroc(s, y) - stats.auroc(scores[b], y),
                                                         ci=stats.interval(boot[k] - boot[b]), p=stats.one_sided_p(boot[k] - boot[b]))
                                                 for b in BASELINES if b != k})
            mres["classes"][cls] = entry
            lines += [f"### {cls} against spoken ({entry['n_positive']} words in {n_pos_rec} recordings, {entry['n_spoken']} spoken)", "",
                      "| score | AUROC [95 % CI] | AP [95 % CI] |", "|---|---|---|"]
            for k, e in entry["scores"].items():
                lines.append(f"| {k} | {e['auroc']:.3f} [{e['auroc_ci'][0]:.3f}, {e['auroc_ci'][1]:.3f}] | "
                             f"{e['ap']:.3f} [{e['ap_ci'][0]:.3f}, {e['ap_ci'][1]:.3f}] |")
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


MARGIN = 0.02
PRIMARY = "neg_d_A"


def _features(d, names, variant="primary"):
    X = np.column_stack([BASELINES[k](d, variant).to_numpy(np.float64) if k in BASELINES else SOURCE_SCORES[k](d, variant).to_numpy(np.float64)
                         for k in names])
    return X


def _tag(variant):
    return "baselines+primary" if variant == "primary" else f"baselines+primary@{variant}"


def fit_combined(split="dev"):
    """For each model and class, logistic models fitted on the dev split: the five baselines, and the five
    baselines with the primary score, once for each operator variant (paper/prereg.md, section 7). Features
    are standardised with the dev means and deviations. The coefficients are written to
    paper/results/rq1/<split>/combined.json and frozen before the test split."""
    from sklearn.linear_model import LogisticRegression

    out = {}
    for model in WHISPERS:
        name = model.split("/")[-1]
        try:
            d = load(split, model)
        except FileNotFoundError:
            continue
        out[name] = {}
        for cls in CLASSES:
            sub = d[d.cls.isin(["spoken", cls])].reset_index(drop=True)
            y = (sub.cls == cls).to_numpy()
            if y.sum() == 0:
                continue
            entry = {}
            fits = [("baselines", list(BASELINES), "primary")] + [(_tag(v), list(BASELINES) + [PRIMARY], v) for v in game.VARIANTS]
            for tag, names, v in fits:
                X = _features(sub, names, v)
                mu, sd = X.mean(0), X.std(0) + 1e-12
                lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit((X - mu) / sd, y)
                entry[tag] = dict(features=names, variant=v, mean=mu.tolist(), sd=sd.tolist(), coef=lr.coef_[0].tolist(),
                                  intercept=float(lr.intercept_[0]))
            out[name][cls] = entry
    write_json(RESULTS / "rq1" / split / "combined.json", dict(fitted_on=split, models=out))
    return out


def _combined_score(d, m):
    X = _features(d, m["features"], m.get("variant", "primary"))
    return ((X - np.asarray(m["mean"])) / np.asarray(m["sd"])) @ np.asarray(m["coef"]) + m["intercept"]


def tests(split, combined_from="dev", n_boot=2000, min_recordings=5):
    """The pre-registered RQ1 tests on a split (paper/prereg.md): H1 primary score above surprisal, H2 not
    worse than the best of the five baselines by more than MARGIN (the best is taken inside every resample),
    H3 the dev-fitted combined model with the primary score above the one without it. Each is run with the
    primary operators and again with every other operator variant (section 7), on the same resamples.
    One-sided bootstrap p-values over recordings, raw, for every test that has at least min_recordings
    recordings with the class. Holm runs in paper.study.family. Writes paper/results/rq1/<split>/tests.json."""
    comb = json.loads((RESULTS / "rq1" / combined_from / "combined.json").read_text())["models"]
    rows = []
    for model in WHISPERS:
        name = model.split("/")[-1]
        try:
            d = load(split, model)
        except FileNotFoundError:
            continue
        for cls in CLASSES:
            sub = d[d.cls.isin(["spoken", cls])].reset_index(drop=True)
            y = (sub.cls == cls).to_numpy()
            n_rec = int(sub[y].recording.nunique())
            base = dict(model=name, cls=cls, n_positive=int(y.sum()), n_recordings_with=n_rec)
            if n_rec < min_recordings or cls not in comb.get(name, {}):
                for v in game.VARIANTS:
                    for h in ("H1", "H2", "H3"):
                        rows.append(dict(base, test=h, variant=v, status="not testable"))
                continue
            scores = {k: f(sub, "primary").to_numpy(np.float64) for k, f in BASELINES.items()}
            scores["comb_without"] = _combined_score(sub, comb[name][cls]["baselines"])
            for v in game.VARIANTS:
                scores[f"{PRIMARY}@{v}"] = SOURCE_SCORES[PRIMARY](sub, v).to_numpy(np.float64)
                scores[f"comb_with@{v}"] = _combined_score(sub, comb[name][cls][_tag(v)])
            boot = _fast_boot(sub.recording.to_numpy(), y, scores, n_boot, SEEDS["bootstrap"])
            point = {k: stats.auroc(s, y) for k, s in scores.items()}
            best_boot = np.max(np.column_stack([boot[k] for k in BASELINES]), axis=1)
            best_point = max(point[k] for k in BASELINES)
            for v in game.VARIANTS:
                pk, ck = f"{PRIMARY}@{v}", f"comb_with@{v}"
                for h, diff, dist in (("H1", point[pk] - point["surprisal"], boot[pk] - boot["surprisal"]),
                                      ("H2", point[pk] - best_point + MARGIN, boot[pk] - best_boot + MARGIN),
                                      ("H3", point[ck] - point["comb_without"], boot[ck] - boot["comb_without"])):
                    rows.append(dict(base, test=h, variant=v, status="tested", statistic=float(diff), ci=stats.interval(dist),
                                     p=stats.one_sided_p(dist), auroc_primary=point[pk], auroc_surprisal=point["surprisal"],
                                     best_baseline=max(BASELINES, key=lambda k: point[k]), auroc_best_baseline=best_point,
                                     auroc_comb_with=point[ck], auroc_comb_without=point["comb_without"]))
    write_json(RESULTS / "rq1" / split / "tests.json", dict(split=split, combined_from=combined_from, margin=MARGIN, primary=PRIMARY,
                                                           n_boot=n_boot, seed=SEEDS["bootstrap"], min_recordings=min_recordings, tests=rows))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["rq1", "fit", "tests"])
    ap.add_argument("split")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    if a.what == "rq1":
        rq1(a.split, a.boot)
    elif a.what == "fit":
        fit_combined(a.split)
    else:
        for r in tests(a.split, n_boot=a.boot):
            print(r)
