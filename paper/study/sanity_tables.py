"""Tables of the sanity checks and the compute statement, from the committed result files.

randomise: the Spearman correlation of each primary three-source score with the trained model's, after each
step of the cascading re-initialisation, and whether it fell below RHO_PASS once the whole decoder was random.
textmap and audiomap: the mean rise in surprisal along the deletion and insertion curves against the seeded
random orders, and the area between the ranked and random curves with a 95 % bootstrap interval over
recordings (text map) or utterances (audio map).
compute: the wall time of every step whose provenance names a GPU, summed into GPU hours.

Usage: python -m paper.study.sanity_tables
Writes paper/results/sanity/tables.json and tables.md, and paper/results/compute.json.
"""
from __future__ import annotations

import json

import numpy as np

from paper.study.common import RESULTS, SEEDS, write_json

RHO_PASS = 0.5
DECODER_DONE = "decoder.embed_tokens+embed_positions+layer_norm"


def _area(rows, ranked, random):
    """Mean over the fractions of (ranked − random) per row, then a bootstrap over the rows' groups."""
    diff = np.array([np.mean(np.subtract(r[ranked], r[random])) for r in rows])
    return diff


def _boot(values, groups, n=2000):
    rng = np.random.default_rng(SEEDS["bootstrap"])
    keys = sorted(set(groups))
    by = {k: values[np.asarray(groups) == k] for k in keys}
    out = np.empty(n)
    for b in range(n):
        out[b] = np.mean(np.concatenate([by[keys[i]] for i in rng.integers(len(keys), size=len(keys))]))
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def sanity():
    out, lines = {}, ["# Sanity checks", ""]
    base = RESULTS / "sanity"
    p = base / "randomise.json"
    if p.exists():
        r = json.loads(p.read_text())
        curve = r["curve"]
        keys = [k for k in curve[0] if k.startswith("rho_") and not k.startswith("rho_abs_")]
        at = next(c for c in curve if c["step"] == DECODER_DONE)
        out["randomise"] = dict(n_windows=r["n_windows"], n_words=r["n_words"], rho_pass=RHO_PASS, after_decoder={k: at[k] for k in keys},
                                passes={k: bool(at[k] < RHO_PASS) for k in keys}, final={k: curve[-1][k] for k in keys})
        lines += [f"## Model randomisation (cascading, {r['model']}, {r['n_words']} words in {r['n_windows']} dev windows)", "",
                  "| re-initialised down to | " + " | ".join(k[4:] for k in keys) + " |", "|---|" + "---|" * len(keys)]
        for c in curve:
            lines.append(f"| {c['step']} | " + " | ".join(f"{c[k]:.3f}" for k in keys) + " |")
        lines += ["", f"Spearman correlation with the trained model's scores. A score passes when its correlation is below {RHO_PASS} once the "
                  "whole decoder is re-initialised.", ""]
    for name, group, label in (("textmap", "recording", "earlier-text map"), ("audiomap", "uid", "WAYS patch map")):
        p = base / f"{name}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        rows = r["words" if name == "textmap" else "tokens"]
        groups = [x[group] for x in rows]
        res = {}
        for curve, random in (("deletion", "deletion_random"), ("insertion", "insertion_random")):
            d = _area(rows, curve, random)
            res[curve] = dict(mean_ranked=np.mean([x[curve] for x in rows], 0).tolist(), mean_random=np.mean([x[random] for x in rows], 0).tolist(),
                              area=float(d.mean()), area_ci=_boot(d, groups))
        out[name] = dict(n=len(rows), n_groups=len(set(groups)), fractions=r["fractions"], **res)
        lines += [f"## Deletion and insertion, {label} ({len(rows)} items from {len(set(groups))} {group}s)", "",
                  "| fraction | " + " | ".join(f"{q:g}" for q in r["fractions"]) + " |", "|---|" + "---|" * len(r["fractions"])]
        for curve in ("deletion", "insertion"):
            lines.append(f"| {curve}, ranked | " + " | ".join(f"{v:.2f}" for v in res[curve]["mean_ranked"]) + " |")
            lines.append(f"| {curve}, random | " + " | ".join(f"{v:.2f}" for v in res[curve]["mean_random"]) + " |")
        lines += ["", f"Area between the ranked and the random deletion curve: {res['deletion']['area']:.3f} nats "
                  f"[{res['deletion']['area_ci'][0]:.3f}, {res['deletion']['area_ci'][1]:.3f}]. Insertion: {res['insertion']['area']:.3f} "
                  f"[{res['insertion']['area_ci'][0]:.3f}, {res['insertion']['area_ci'][1]:.3f}].", ""]
    write_json(base / "tables.json", out)
    (base / "tables.md").write_text("\n".join(lines) + "\n")


def compute():
    """GPU hours from every provenance record that names a GPU, by step."""
    rows = []
    for p in sorted(RESULTS.rglob("provenance__*.json")):
        m = json.loads(p.read_text())
        if m.get("gpu") and m.get("wall_seconds"):
            rows.append(dict(file=str(p.relative_to(RESULTS)), step=m.get("step"), gpu=m["gpu"], seconds=float(m["wall_seconds"])))
    total = sum(r["seconds"] for r in rows) / 3600
    write_json(RESULTS / "compute.json", dict(gpu_hours=round(total, 3), steps=rows))
    return total


if __name__ == "__main__":
    sanity()
    print(f"GPU hours recorded so far: {compute():.2f}")
