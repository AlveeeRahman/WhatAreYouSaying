"""Counts of the benchmark and the constants of the design, in one file the draft can cite.

The constants are read from the study code's own module-level assignments (parsed, not imported, so this
runs without PyTorch), and the counts from the committed benchmark manifest and RQ2 item lists. A number in the draft that
describes the setup cites paper/results/facts.json, so changing a constant in the code changes the draft.

Usage: python -m paper.study.facts
"""
from __future__ import annotations

import ast
import json

from paper.study.common import PAPER, RESULTS, write_json

CONSTANTS = {
    "bench": ("BLOCK_S", "MIN_BLOCK_S", "MIN_UTTS", "PAUSES", "FILLS", "ROOM_DB", "NOISE_DB"),
    "common": ("SR", "SEEDS", "REVISIONS", "WHISPERS"),
    "rq1": ("K_SPOKEN",),
    "tables": ("CLASSES", "MARGIN", "PRIMARY"),
    "stats": (),
    "text": ("K_WORDS", "SIZES"),
    "tables_rq2": ("DATASETS", "MODELS", "N_STRATA"),
    "sanity": ("MODEL", "FRACTIONS", "AUDIO_FRACTIONS", "N_RANDOM", "INIT"),
    "sanity_tables": ("RHO_PASS",),
}
DEFAULTS = {"stats": {"interval": ("level",)}, "tables": {"tests": ("min_recordings",)}}


def _literal(node):
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "dict":
        return {k.arg: ast.literal_eval(k.value) for k in node.keywords}
    return ast.literal_eval(node)


def constants():
    out = {}
    for module, names in CONSTANTS.items():
        tree = ast.parse((PAPER / "study" / f"{module}.py").read_text())
        found = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in names:
                value = _literal(node.value)
                if isinstance(value, dict):
                    value = {"/".join(k) if isinstance(k, tuple) else k: v for k, v in value.items()}
                found[node.targets[0].id] = list(value) if isinstance(value, tuple) else value
        missing = set(names) - set(found)
        if missing:
            raise KeyError(f"{module}: {sorted(missing)}")
        for fn, args in DEFAULTS.get(module, {}).items():
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn)
            pos = node.args.args[len(node.args.args) - len(node.args.defaults):]
            for a, d in zip(pos, node.args.defaults, strict=True):
                if a.arg in args:
                    found[f"{fn}_{a.arg}"] = ast.literal_eval(d)
        out[module] = found
    return out


def bench_counts():
    rows = json.loads((RESULTS / "bench" / "manifest.json").read_text())
    out = {}
    for split in ("dev", "test"):
        r = [x for x in rows if x["split"] == split]
        spk = {x["speaker"]: x["sex"] for x in r}
        out[split] = dict(
            recordings=len(r), speakers=len(spk), female=sum(v == "F" for v in spk.values()), male=sum(v == "M" for v in spk.values()),
            utterances=sum(len(x["utterances"]) for x in r), speech_hours=sum(x["speech_s"] for x in r) / 3600,
            audio_hours=sum(x["duration"] for x in r) / 3600, pause_hours=sum(x["pause_s"] for x in r) / 3600,
            per_fill={f: sum(x["fill"] == f for x in r) for f in sorted({x["fill"] for x in r})},
            per_pause={f"{p:g}": sum(x["pause_s"] == p for x in r) for p in sorted({x["pause_s"] for x in r})})
    out["recordings"] = len(rows)
    out["speaker_overlap"] = len({x["speaker"] for x in rows if x["split"] == "dev"} & {x["speaker"] for x in rows if x["split"] == "test"})
    return out


def text_counts():
    out = {}
    for split in ("dev", "test"):
        out[split] = {}
        for ds in ("ragtruth", "halueval"):
            p = RESULTS / "rq2" / split / f"items__{ds}.json"
            if p.exists():
                r = json.loads(p.read_text())
                out[split][ds] = dict(answers=len(r), hallucinated=sum(x["y"] for x in r), groups=len({x["group"] for x in r}),
                                      generators=len({x["generator"] for x in r}))
    return out


def main():
    write_json(RESULTS / "facts.json", dict(constants=constants(), bench=bench_counts(), text=text_counts()))


if __name__ == "__main__":
    main()
