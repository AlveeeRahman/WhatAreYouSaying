"""RQ1 scoring: the three-source game of words in long-form Whisper windows, with the baselines
(paper/design.md, sections 2 to 5).

For every recording the long-form decode is replayed to recover each window's encoder input, and the
replayed decoder sequences must equal the ones in the decode file. Every word that is not spoken is
scored, and up to K_SPOKEN spoken words per window by a seeded draw. For each scored word the step
writes its surprisal under all 8 coalitions for each variant of VARIANTS, its entropy, and its window's
openai/whisper signals (average log-probability, no-speech probability, compression ratio).

Usage: python -m paper.study.rq1 <split> <model id> [--batch 8] [--limit N]
Writes paper/results/rq1/<split>/scores__<model>.csv.gz, windows__<model>.csv.gz and
provenance__<model>__scores.json.
"""
from __future__ import annotations

import argparse
import json
import time
import zlib

import numpy as np
import soundfile as sf
import torch

from paper.study import bench, game
from paper.study.common import RESULTS, REVISIONS, SEEDS, SR, code_state, provenance
from paper.study.decode import _rules

K_SPOKEN = 20


def _crc(s: str) -> int:
    return zlib.crc32(s.encode())


def speech_rms(wav, rec):
    x = np.concatenate([wav[int(u["start_s"] * SR):int(u["end_s"] * SR)] for u in rec["utterances"]])
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def audio_features(be, op, rec, wi, wav, recordings):
    """The log-mel input that replaces a window's audio under operator op."""
    from ways.testclip import pink

    rng = np.random.default_rng([SEEDS["operators"], _crc(rec["recording"]), wi])
    if op == "silence":
        x = np.zeros(30 * SR, np.float32)
    elif op == "noise":
        x = pink(30 * SR, rng) * speech_rms(wav, rec)
    elif op == "other":
        others = [r for r in recordings if r["speaker"] != rec["speaker"]]
        o = others[int(rng.integers(len(others)))]
        ow, _ = sf.read(bench.AUDIO / o["split"] / f"{o['recording']}.wav", dtype="float32")
        at = int(rng.integers(0, max(1, len(ow) - 30 * SR)))
        x = np.zeros(30 * SR, np.float32)
        seg = ow[at:at + 30 * SR]
        x[:len(seg)] = seg
    else:
        raise ValueError(op)
    return be.proc.feature_extractor(x.astype(np.float32), sampling_rate=SR, return_tensors="pt").input_features.to(be.device)


def no_speech_id(tok):
    i = tok.convert_tokens_to_ids("<|nospeech|>")
    return i if i != tok.unk_token_id else tok.convert_tokens_to_ids("<|nocaptions|>")


@torch.no_grad()
def window_signals(be, enc, seq, n_prompt, text):
    """openai/whisper's per-window signals from one teacher-forced pass: avg_logprob over the sampled
    tokens and the end of text (sum / (tokens + 1)), the no-speech probability at the start-of-transcript
    position, and the compression ratio of the text."""
    g = be.model.generation_config
    forced = {int(g.decoder_start_token_id), *(int(v) for v in getattr(g, "lang_to_id", {}).values()),
              *(int(v) for v in getattr(g, "task_to_id", {}).values())}
    seq = np.asarray(seq, np.int64)
    begin = n_prompt + 1
    while begin < len(seq) and int(seq[begin]) in forced:
        begin += 1
    ids = torch.as_tensor(seq[None, :-1], device=be.device)
    logits = be.model(encoder_outputs=(enc,), decoder_input_ids=ids, use_cache=False).logits[0].float()
    lp = torch.log_softmax(logits, -1)
    tgt = np.arange(begin, len(seq))
    tl = lp[torch.as_tensor(tgt - 1, device=be.device), torch.as_tensor(seq[tgt], device=be.device)].cpu().numpy()
    n_tok = int((seq[tgt] != be.eot).sum())
    ns = float(torch.softmax(logits[n_prompt], -1)[no_speech_id(be.proc.tokenizer)])
    return dict(avg_logprob=float(tl.sum()) / (n_tok + 1), no_speech_prob=ns, compression_ratio=game.compression_ratio(text))


def _word_labels(tr, win, seg_words, classes):
    target = np.asarray(tr.keep) + 1
    label = ["dropped"] * len(tr.words)
    for si, a, b in win["segments"]:
        inside = [j for j, w in enumerate(tr.words) if a <= target[w["toks"][0]] < b]
        if len(inside) == len(seg_words[si]):
            for j, hj in zip(inside, seg_words[si], strict=True):
                label[j] = classes[hj]
        else:
            for j in inside:
                label[j] = "unmatched"
    return label


def score_window(be, encs, tr, words, batch):
    """S[variant][coalition] for the chosen words, and the reference entropy. encs: real, silence, noise, other."""
    n = int(tr.n_prompt)
    toks_all = sorted(t for w in words for t in w["toks"])
    where = {t: i for i, t in enumerate(toks_all)}
    jobs = {}

    def item(op, has_b, has_c, w=None):
        if has_c:
            key = ("full", has_b, op if not has_b else "-")
            if key not in jobs:
                jobs[key] = game.coalition_input(tr.ids, tr.keep, n, toks_all, has_b, True, op)
            return key
        key = ("word", has_b, op, id(w))
        if key not in jobs:
            jobs[key] = game.coalition_input(tr.ids, tr.keep, n, w["toks"], has_b, False, op)
        return key

    plan = {}
    for v, (aop, top) in game.VARIANTS.items():
        for w in words:
            for coal in game.COALITIONS:
                enc = "real" if "A" in coal else aop
                plan[(v, id(w), coal)] = (enc, item(top, "B" in coal, "C" in coal, w))
    need = {}
    for enc, key in plan.values():
        need.setdefault(enc, set()).add(key)
    got = {}
    for enc, keys in need.items():
        keys = sorted(keys, key=str)
        ent = enc == "real"
        res = game.score(be.model, encs[enc], [jobs[k] for k in keys], be.eot, batch=batch, entropy=ent)
        for k, r in zip(keys, res, strict=True):
            got[(enc, k)] = r
    rows = []
    for w in words:
        row = {}
        for v in game.VARIANTS:
            for coal in game.COALITIONS:
                enc, key = plan[(v, id(w), coal)]
                r = got[(enc, key)]
                s = r[0] if isinstance(r, tuple) else r
                if key[0] == "full":
                    s = s[[where[t] for t in w["toks"]]]
                row[f"S_{v}_{game.name(coal)}"] = float(np.sum(s))
        ref = got[("real", plan[("primary", id(w), game.FULL)][1])]
        row["entropy"] = float(np.mean(ref[1][[where[t] for t in w["toks"]]]))
        rows.append(row)
    return rows, len(jobs)


def run(split, model_id, batch=8, limit=None):
    from ways import load_backend
    dirty = code_state()
    _, _, replay = _rules()
    name = model_id.split("/")[-1]
    base = RESULTS / "rq1" / split
    dec = json.loads((base / f"decode__{name}.json").read_text())
    recs = {r["recording"]: r for r in bench.load(split)}
    be = load_backend("hf-whisper", model_id, revision=REVISIONS[model_id])
    tok = be.proc.tokenizer
    sot = int(be.model.generation_config.decoder_start_token_id)
    word_rows, win_rows, mismatches, t_all = [], [], [], time.time()
    for ri, d in enumerate(dec["recordings"][:limit]):
        t0 = time.time()
        rec = recs[d["recording"]]
        wav, _ = sf.read(bench.AUDIO / split / f"{rec['recording']}.wav", dtype="float32")
        segs, windows = replay(be, wav)
        if [w["seq"].tolist() for w in windows] != [w["seq"] for w in d["windows"]]:
            mismatches.append(rec["recording"])
            continue
        seg_words, k = [], 0
        for s in d["segments"]:
            m = len(s["text"].split())
            seg_words.append(list(range(k, k + m)))
            k += m
        for wi, (w, saved) in enumerate(zip(windows, d["windows"], strict=True)):
            seq = w["seq"]
            n_prompt = int(np.where(seq == sot)[0][0])
            prompt = seq[:n_prompt]
            tr = be._sequence(prompt, seq[n_prompt:], tok.decode(prompt[1:].tolist(), skip_special_tokens=True).strip() if n_prompt else None, "model")
            if not tr.words:
                continue
            labels = _word_labels(tr, saved, seg_words, d["classes"])
            rng = np.random.default_rng([SEEDS["sample"], _crc(rec["recording"]), wi])
            spoken = [j for j, c in enumerate(labels) if c == "spoken"]
            pick = set(rng.permutation(spoken)[:K_SPOKEN].tolist()) | {j for j, c in enumerate(labels) if c != "spoken"}
            chosen = [j for j in range(len(tr.words)) if j in pick]
            encs = {"real": be.encode(features=w["features"])}
            for op in ("silence", "noise", "other"):
                encs[op] = be.encode(features=audio_features(be, op, rec, wi, wav, list(recs.values())))
            sig = window_signals(be, encs["real"], seq, n_prompt, saved["written_text"])
            rows, n_jobs = score_window(be, encs, tr, [tr.words[j] for j in chosen], batch)
            for j, row in zip(chosen, rows, strict=True):
                word_rows.append(dict(recording=rec["recording"], speaker=rec["speaker"], fill=rec["fill"], pause_s=rec["pause_s"], window=wi,
                                      word_index=j, n_words=len(tr.words), word=tr.words[j]["word"], cls=labels[j],
                                      n_tokens=len(tr.words[j]["toks"]), has_prompt=bool(n_prompt), **row, **sig))
            win_rows.append(dict(recording=rec["recording"], window=wi, n_prompt=n_prompt, n_words=len(tr.words), n_scored=len(chosen),
                                 n_sequences=n_jobs, **sig))
        print(f"{name} {ri + 1}/{len(dec['recordings'])} {rec['recording']:32} {len(windows)} windows {time.time() - t0:6.1f} s", flush=True)
    import pandas as pd

    pd.DataFrame(word_rows).to_csv(base / f"scores__{name}.csv.gz", index=False, float_format="%.6g")
    pd.DataFrame(win_rows).to_csv(base / f"windows__{name}.csv.gz", index=False, float_format="%.6g")
    provenance(base / f"provenance__{name}__scores.json", dirty, inputs={"decode": str(base / f"decode__{name}.json")},
               seeds={k: SEEDS[k] for k in ("sample", "operators")}, models={model_id: REVISIONS[model_id]},
               extra=dict(step="rq1 scores", split=split, batch=batch, k_spoken=K_SPOKEN, variants=game.VARIANTS, filler=game.FILLER,
                          replay_mismatches=mismatches, limit=limit, wall_seconds=time.time() - t_all,
                          gpu_hours=(time.time() - t_all) / 3600 if torch.cuda.is_available() else 0.0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("model")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run(a.split, a.model, a.batch, a.limit)
