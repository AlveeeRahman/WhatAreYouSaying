"""Long-form Whisper decoding of the benchmark, as the 1.0.0 reproduction decoded it, with every window
recorded, and the class of every word (paper/design.md, section 4).

The replay is experiments/hallucination_case.py's: greedy, timestamps on, conditioning on the previous
window's text on, no temperature fallback, with each window's full decoder sequence taken from the
generate output. The word classes use that experiment's rules, fixed before the 1.0.0 word-sources run.
Words written in a window but cut before they became a segment are counted per window as dropped.

Usage: python -m paper.study.decode <split> <model id> [<model id> ...]
Writes paper/results/rq1/<split>/decode__<model>.json and provenance__<model>__decode.json.
"""
import json
import sys
import time

import numpy as np
import soundfile as sf

from paper.study import bench
from paper.study.common import REPO, RESULTS, REVISIONS, SEEDS, SR, provenance, write_json

sys.path.insert(0, str(REPO / "experiments"))


def _rules():
    import hallucination_case as hc

    return hc._label_words, hc._word_classes, hc._replay


def label(segments, reference):
    """The class of every word of the segments, in order: spoken, copy, invented, loop or other."""
    label_words, word_classes, _ = _rules()
    words = [w for s in segments for w in s["text"].split()]
    row = dict(segments=segments, made_up=label_words(words, reference))
    return word_classes(row, reference)


def decode(split, model_id):
    from ways import load_backend
    from ways.provenance import git_dirty

    _, _, replay = _rules()
    dirty = git_dirty()
    name = model_id.split("/")[-1]
    be = load_backend("hf-whisper", model_id, revision=REVISIONS[model_id])
    sot = int(be.model.generation_config.decoder_start_token_id)
    tok = be.proc.tokenizer
    out, t_all = [], time.time()
    for r in bench.load(split):
        t0 = time.time()
        wav, sr = sf.read(bench.AUDIO / split / f"{r['recording']}.wav", dtype="float32")
        assert sr == SR
        segs, windows = replay(be, wav)
        segments = [dict(start=s["start"], end=s["end"], text=s["text"]) for s in segs]
        ref = " ".join(u["text"] for u in r["utterances"])
        classes = label(segments, ref)
        k, seg_words = 0, []
        for s in segments:
            n = len(s["text"].split())
            seg_words.append(list(range(k, k + n)))
            k += n
        wins = []
        for w in windows:
            seq = w["seq"]
            n_prompt = int(np.where(seq == sot)[0][0])
            kept = [si for si, _, _ in w["segments"]]
            wins.append(dict(seq=seq.tolist(), n_prompt=n_prompt, segments=[[si, a, b] for si, a, b in w["segments"]],
                             kept_words=sum(len(seg_words[si]) for si in kept),
                             written_text=tok.decode(seq[n_prompt:].tolist(), skip_special_tokens=True).strip()))
        out.append(dict(recording=r["recording"], segments=segments, classes=classes, windows=wins, seconds=time.time() - t0))
        c = {k: classes.count(k) for k in ("spoken", "invented", "loop", "copy", "other")}
        print(f"{name} {r['recording']:32} windows {len(wins)} " + " ".join(f"{k} {v}" for k, v in c.items()), flush=True)
    base = RESULTS / "rq1" / split
    write_json(base / f"decode__{name}.json", dict(model=model_id, revision=REVISIONS[model_id], split=split, recordings=out))
    provenance(base / f"provenance__{name}__decode.json", dirty, inputs={"manifest": str(bench.OUT / "manifest.json")},
               seeds={k: SEEDS[k] for k in ("split", "build")}, models={model_id: REVISIONS[model_id]},
               extra=dict(step="decode", split=split, decoding="greedy long-form, timestamps, condition_on_prev_tokens on, no fallback",
                          wall_seconds=time.time() - t_all))


def counts(split, model_id):
    """Words per class over a split's decode file."""
    name = model_id.split("/")[-1]
    d = json.loads((RESULTS / "rq1" / split / f"decode__{name}.json").read_text())
    from collections import Counter

    c = Counter(x for r in d["recordings"] for x in r["classes"])
    rec = Counter(k for r in d["recordings"] for k in set(r["classes"]))
    return dict(words=dict(c), recordings_with=dict(rec))


if __name__ == "__main__":
    for mid in sys.argv[2:]:
        decode(sys.argv[1], mid)
