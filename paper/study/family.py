"""Holm's correction over every pre-registered test of both questions (paper/prereg.md, sections 7 and 10).

Reads the raw one-sided p-values of paper/results/rq1/<split>/tests.json and
paper/results/rq2/<split>/tests.json. The tests with the primary operators form the pre-registered family.
The same tests under each other operator variant form one family per variant, adjusted the same way, and a
test's conclusion changes under a variant when it holds there and not with the primary operators, or the
reverse. Writes paper/results/tests__<split>.json.

Usage: python -m paper.study.family <split>
"""
from __future__ import annotations

import argparse
import json

from paper.study import stats
from paper.study.common import RESULTS, write_json

ALPHA = 0.05


def _base(key):
    return key.split("@")[0]


def family(split):
    rows = []
    rq1 = RESULTS / "rq1" / split / "tests.json"
    if rq1.exists():
        for r in json.loads(rq1.read_text())["tests"]:
            v = r.get("variant", "primary")
            key = f"rq1/{r['model']}/{r['cls']}/{r['test']}" + ("" if v == "primary" else f"@{v}")
            rows.append(dict(id=key, question="RQ1", variant=v, status=r["status"], statistic=r.get("statistic"), ci=r.get("ci"), p=r.get("p")))
    rq2 = RESULTS / "rq2" / split / "tests.json"
    if rq2.exists():
        for r in json.loads(rq2.read_text())["tests"]:
            rows.append(dict(id=f"rq2/{r['id']}", question="RQ2", variant=r.get("variant", "primary"), status="tested",
                             statistic=r["statistic"], ci=r["ci"], p=r["p"]))
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    for v in variants:
        adj = stats.holm({r["id"]: r["p"] for r in rows if r["variant"] == v and r["status"] == "tested"})
        for r in rows:
            if r["id"] in adj:
                r["p_holm"] = adj[r["id"]]
                r["holds"] = bool(adj[r["id"]] < ALPHA)
    primary = {r["id"]: r for r in rows if r["variant"] == "primary"}
    sens = {}
    for v in variants:
        if v == "primary":
            continue
        vr = [r for r in rows if r["variant"] == v and r["status"] == "tested"]
        changed = [r["id"] for r in vr if _base(r["id"]) in primary and primary[_base(r["id"])].get("holds") is not None
                   and r["holds"] != primary[_base(r["id"])]["holds"]]
        sens[v] = dict(n_tested=len(vr), n_holds=sum(r["holds"] for r in vr), changed=changed)
    tested = [r for r in primary.values() if r["status"] == "tested"]
    out = dict(split=split, alpha=ALPHA, n_tested=len(tested), n_holds=sum(r["holds"] for r in tested), tests=list(primary.values()),
               sensitivity=sens, variant_tests=[r for r in rows if r["variant"] != "primary"])
    write_json(RESULTS / f"tests__{split}.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    a = ap.parse_args()
    o = family(a.split)
    print(f"{o['n_holds']} of {o['n_tested']} pre-registered tests hold after Holm at {o['alpha']}")
    for v, e in o["sensitivity"].items():
        print(f"  {v}: {e['n_holds']} of {e['n_tested']} hold, {len(e['changed'])} conclusions change")
