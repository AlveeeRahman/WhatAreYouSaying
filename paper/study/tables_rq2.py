"""RQ2 tables from the committed score files (paper/design.md, section 6), never typed by hand.

Word level (RAGTruth): a word is hallucinated when it overlaps an annotated span. Answer level (RAGTruth
and HaluEval): an answer is hallucinated when it has a span (RAGTruth) or is HaluEval's hallucinated
answer. Every score is reported plain, within strata of answer length (and of relative word position at
word level) with the stratum edges fixed on the dev split, and through logistic models with length and
position as covariates, fitted on dev and evaluated on the split given. Intervals come from a cluster
bootstrap over RAGTruth sources or HaluEval questions.

Usage: python -m paper.study.tables_rq2 <split> [--boot 2000]
Writes paper/results/rq2/<split>/tables.json and tables.md (and strata.json and covariates.json for dev).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from paper.study import stats
from paper.study.common import RESULTS, SEEDS, write_json
from paper.study.tables import _fast_boot

DATASETS = ("ragtruth", "halueval")
MODELS = ("Qwen3-4B", "Phi-4-mini-instruct")
WORD_SCORES = {
    "surprisal": lambda d: d["S_primary_ABC"],
    "entropy": lambda d: d["entropy"],
    "neg_d_A": lambda d: -d["d_A_primary"],
    "neg_phi_A": lambda d: -d["phi_A_primary"],
    "neg_d_A_other": lambda d: -d["d_A_other"],
    "phi_C": lambda d: d["phi_C_primary"],
}
VARIANTS = ("primary", "filler", "mask", "other")
WORD_SCORES |= {f"neg_d_A@{v}": (lambda d, v=v: -d[f"d_A_{v}"]) for v in VARIANTS[1:]}
N_STRATA = 3


def load(split, dataset, model):
    d = pd.read_csv(RESULTS / "rq2" / split / f"scores__{dataset}__{model}.csv.gz")
    d = stats.add_game(d, list(VARIANTS))
    d["rel_pos"] = d.word_index / d.n_words.clip(lower=1)
    d["log_len"] = np.log(d.n_words.clip(lower=1))
    return d


def answers(d):
    """One row per answer: label, length and the mean and max of each word score over its scored words."""
    agg = {"y_answer": "first", "group": "first", "n_words": "first", "log_len": "first"}
    rows = d.groupby("item").agg(agg)
    for k, f in WORD_SCORES.items():
        s = f(d)
        rows[f"mean_{k}"] = s.groupby(d["item"]).mean()
        rows[f"max_{k}"] = s.groupby(d["item"]).max()
    return rows.reset_index()


def _edges(x, n=N_STRATA):
    return np.quantile(x, np.linspace(0, 1, n + 1)[1:-1]).tolist()


def _stratified_auroc(score, y, strata):
    """Mean of the within-stratum AUROCs, weighted by the number of positive-negative pairs in each."""
    num = den = 0.0
    for s in np.unique(strata):
        m = strata == s
        n1, n0 = int(y[m].sum()), int((~y[m]).sum())
        if n1 and n0:
            num += stats.auroc(score[m], y[m]) * n1 * n0
            den += n1 * n0
    return num / den if den else float("nan")


def _logit_fit(X, y):
    from sklearn.linear_model import LogisticRegression

    mu, sd = X.mean(0), X.std(0) + 1e-12
    lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit((X - mu) / sd, y)
    return dict(mean=mu.tolist(), sd=sd.tolist(), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))


def _logit_score(X, m):
    return ((X - np.asarray(m["mean"])) / np.asarray(m["sd"])) @ np.asarray(m["coef"]) + m["intercept"]


def _covariates(frame, level):
    if level == "word":
        return np.column_stack([frame.rel_pos, frame.log_len, frame.rel_pos * frame.log_len])
    return np.column_stack([frame.log_len])


def fit_dev():
    """Strata edges and covariate models from the dev split, frozen for the test split."""
    strata, cov = {}, {}
    for ds in DATASETS:
        for model in MODELS:
            try:
                d = load("dev", ds, model)
            except FileNotFoundError:
                continue
            key = f"{ds}/{model}"
            a = answers(d)
            strata[key] = dict(answer_len=_edges(a.n_words), word_pos=_edges(d.rel_pos))
            cov[key] = {}
            levels = (("word", d, d.y.to_numpy(bool)),) if ds == "ragtruth" else ()
            levels += (("answer", a, a.y_answer.to_numpy(bool)),)
            for level, frame, y in levels:
                base = _covariates(frame, level)
                cov[key][level] = {"covariates": _logit_fit(base, y)}
                names = WORD_SCORES if level == "word" else [f"mean_{k}" for k in WORD_SCORES] + [f"max_{k}" for k in WORD_SCORES]
                for k in names:
                    s = (WORD_SCORES[k](frame) if level == "word" else frame[k]).to_numpy(np.float64)
                    cov[key][level][k] = _logit_fit(np.column_stack([base, s]), y)
    write_json(RESULTS / "rq2" / "dev" / "strata.json", strata)
    write_json(RESULTS / "rq2" / "dev" / "covariates.json", cov)


def tables(split, n_boot=2000):
    strata = json.loads((RESULTS / "rq2" / "dev" / "strata.json").read_text())
    cov = json.loads((RESULTS / "rq2" / "dev" / "covariates.json").read_text())
    out, lines = {}, [f"# RQ2 tables, {split} split", ""]
    for ds in DATASETS:
        for model in MODELS:
            try:
                d = load(split, ds, model)
            except FileNotFoundError:
                continue
            key = f"{ds}/{model}"
            res = {}
            a = answers(d)
            a_strata = np.digitize(a.n_words, strata[key]["answer_len"])
            levels = []
            if ds == "ragtruth":
                w_strata = np.digitize(d.rel_pos, strata[key]["word_pos"]) * 10 + np.digitize(d.n_words, strata[key]["answer_len"])
                levels.append(("word", d, d.y.to_numpy(bool), {k: f(d).to_numpy(np.float64) for k, f in WORD_SCORES.items()}, w_strata))
            levels.append(("answer", a, a.y_answer.to_numpy(bool), {k: a[k].to_numpy(np.float64) for k in a.columns if k.startswith(("mean_", "max_"))}
                           | {"length": a.n_words.to_numpy(np.float64)}, a_strata))
            for level, frame, y, scores, st in levels:
                base_score = _logit_score(_covariates(frame, level), cov[key][level]["covariates"])
                comb = {k: _logit_score(np.column_stack([_covariates(frame, level), s]), cov[key][level][k]) for k, s in scores.items() if k in cov[key][level]}
                allsc = dict(scores) | {f"cov+{k}": v for k, v in comb.items()} | {"covariates": base_score}
                boot = _fast_boot(frame.group.to_numpy(), y, allsc, n_boot, SEEDS["bootstrap"])
                rows = {}
                for k, s in allsc.items():
                    rows[k] = dict(auroc=stats.auroc(s, y), ci=stats.interval(boot[k]), ap=stats.average_precision(s, y),
                                   stratified_auroc=_stratified_auroc(s, y, st))
                    if k.startswith("cov+"):
                        rows[k]["gain_over_covariates"] = dict(diff=rows[k]["auroc"] - stats.auroc(base_score, y),
                                                               ci=stats.interval(boot[k] - boot["covariates"]),
                                                               p=stats.one_sided_p(boot[k] - boot["covariates"]))
                res[level] = dict(n=int(len(y)), n_positive=int(y.sum()), n_groups=int(frame.group.nunique()), scores=rows)
                lines += [f"## {ds}, {model}, {level} level ({int(y.sum())} of {len(y)} hallucinated)", "",
                          "| score | AUROC [95 % CI] | AUROC within length/position strata | AP |", "|---|---|---|---|"]
                for k, r in rows.items():
                    lines.append(f"| {k} | {r['auroc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['stratified_auroc']:.3f} | {r['ap']:.3f} |")
                lines.append("")
            out[key] = res
    write_json(RESULTS / "rq2" / split / "tables.json", dict(split=split, n_boot=n_boot, seed=SEEDS["bootstrap"], results=out))
    (RESULTS / "rq2" / split / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


PRIMARY = "neg_d_A"


def _tests(v):
    p = PRIMARY if v == "primary" else f"{PRIMARY}@{v}"
    return (("H4", "word", f"cov+{p}", "covariates"),
            ("H5", "word", f"cov+{p}", "cov+surprisal"),
            ("H6", "answer", f"cov+mean_{p}", "covariates"))


def _cov_score(frame, level, name, m):
    base = _covariates(frame, level)
    if name == "covariates":
        return _logit_score(base, m["covariates"])
    k = name.removeprefix("cov+")
    s = (WORD_SCORES[k](frame) if level == "word" else frame[k]).to_numpy(np.float64)
    return _logit_score(np.column_stack([base, s]), m[k])


def tests(split, n_boot=10000):
    """The pre-registered RQ2 tests (paper/prereg.md): with the dev-fitted covariate models, H4 the primary
    score adds to length and position at word level, H5 it beats surprisal with the same covariates, H6 its
    answer mean adds to length at answer level. Each is run with the primary operator and again with the
    filler, mask and other variants (paper/prereg.md, section 7), on the same resamples. One-sided bootstrap
    p-values over sources or questions, raw. Holm runs in paper.study.family. Writes
    paper/results/rq2/<split>/tests.json."""
    cov = json.loads((RESULTS / "rq2" / "dev" / "covariates.json").read_text())
    rows = []
    for ds in DATASETS:
        for model in MODELS:
            try:
                d = load(split, ds, model)
            except FileNotFoundError:
                continue
            a = answers(d)
            frames = {"word": (d, d.y.to_numpy(bool))} if ds == "ragtruth" else {}
            frames["answer"] = (a, a.y_answer.to_numpy(bool))
            for level, (frame, y) in frames.items():
                m = cov[f"{ds}/{model}"][level]
                todo = [(v, *t) for v in VARIANTS for t in _tests(v) if t[1] == level]
                names = sorted({t[3] for t in todo} | {t[4] for t in todo})
                scores = {k: _cov_score(frame, level, k, m) for k in names}
                boot = _fast_boot(frame.group.to_numpy(), y, scores, n_boot, SEEDS["bootstrap"])
                point = {k: stats.auroc(s, y) for k, s in scores.items()}
                for v, h, _, top, ref in todo:
                    dist = boot[top] - boot[ref]
                    rows.append(dict(id=f"{ds}/{model}/{h}" + ("" if v == "primary" else f"@{v}"), test=h, variant=v, dataset=ds, model=model,
                                     level=level, score=top, reference=ref, n=int(len(y)), n_positive=int(y.sum()),
                                     n_groups=int(frame.group.nunique()), auroc=point[top], auroc_reference=point[ref],
                                     statistic=point[top] - point[ref], ci=stats.interval(dist), p=stats.one_sided_p(dist)))
    write_json(RESULTS / "rq2" / split / "tests.json", dict(split=split, primary=PRIMARY, n_boot=n_boot, seed=SEEDS["bootstrap"], tests=rows))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--tests", action="store_true", help="run the pre-registered tests only")
    a = ap.parse_args()
    if a.tests:
        for r in tests(a.split, a.boot):
            print(r)
    else:
        if a.split == "dev":
            fit_dev()
        tables(a.split, a.boot)
