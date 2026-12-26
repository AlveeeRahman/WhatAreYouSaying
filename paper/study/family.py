"""Holm's correction over every pre-registered test of both questions (paper/prereg.md, section 10).

Reads the raw one-sided p-values of paper/results/rq1/<split>/tests.json and
paper/results/rq2/<split>/tests.json, adjusts them as one family and writes
paper/results/tests__<split>.json with each test's raw and adjusted p and whether it holds.

Usage: python -m paper.study.family <split>
"""
from __future__ import annotations

import argparse
import json

from paper.study import stats
from paper.study.common import RESULTS, write_json

ALPHA = 0.05


def family(split):
    rows, pvals = [], {}
    rq1 = RESULTS / "rq1" / split / "tests.json"
    if rq1.exists():
        for r in json.loads(rq1.read_text())["tests"]:
            key = f"rq1/{r['model']}/{r['cls']}/{r['test']}"
            rows.append(dict(id=key, question="RQ1", status=r["status"], statistic=r.get("statistic"), ci=r.get("ci"), p=r.get("p")))
            if r["status"] == "tested":
                pvals[key] = r["p"]
    rq2 = RESULTS / "rq2" / split / "tests.json"
    if rq2.exists():
        for r in json.loads(rq2.read_text())["tests"]:
            key = f"rq2/{r['id']}"
            rows.append(dict(id=key, question="RQ2", status="tested", statistic=r["statistic"], ci=r["ci"], p=r["p"]))
            pvals[key] = r["p"]
    adj = stats.holm(pvals)
    for r in rows:
        if r["id"] in adj:
            r["p_holm"] = adj[r["id"]]
            r["holds"] = bool(adj[r["id"]] < ALPHA)
    out = dict(split=split, alpha=ALPHA, n_tested=len(pvals), n_holds=sum(bool(r.get("holds")) for r in rows), tests=rows)
    write_json(RESULTS / f"tests__{split}.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    a = ap.parse_args()
    o = family(a.split)
    print(f"{o['n_holds']} of {o['n_tested']} pre-registered tests hold after Holm at {o['alpha']}")
