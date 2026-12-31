"""Faithfulness and sanity checks (paper/design.md, section 7), on whisper-base and dev data only.

randomise  Model parameter randomisation (Adebayo et al. 2018, cascading form): the decoder's layers are
           re-initialised from the top down, then the decoder's embeddings, then the encoder's layers
           from the top down. After each step the primary three-source scores of the same words are
           computed again, and their Spearman rank correlation with the trained model's (signed and of
           absolute values) is recorded.
textmap    Deletion and insertion curves of the earlier-text map: for words whose window has earlier
           text, the earlier-text tokens are ranked by how much the word's surprisal rises when each one
           alone is deleted. The top fraction q is deleted (deletion) or only it is kept (insertion), against
           the same fractions in seeded random orders.
audiomap   Deletion and insertion curves of the WAYS patch map on single LibriSpeech utterances of dev
           speakers: each token's patches are ranked by their erasure rise, and the top fraction is erased
           together (deletion) or everything but it is erased (insertion), against seeded random sets.

Usage: python -m paper.study.sanity <randomise|textmap|audiomap> [--n N]
Writes paper/results/sanity/<check>.json and provenance__<check>.json.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import soundfile as sf
import torch

from paper.study import bench, game
from paper.study.common import RESULTS, REVISIONS, SEEDS, SR, code_state, provenance, write_json
from paper.study.decode import _rules

MODEL = "openai/whisper-base"
OUT = RESULTS / "sanity"
FRACTIONS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
AUDIO_FRACTIONS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)
N_RANDOM = 5
INIT = "truncated normal, std 0.02, cut at 2 std, biases 0, LayerNorm weight 1 and bias 0"


def _backend():
    from ways import load_backend

    return load_backend("hf-whisper", MODEL, revision=REVISIONS[MODEL])


def _windows(be, n, need_prompt=False):
    """Dev windows of whisper-base's long-form decode, from the recordings in manifest order, each with its
    encoder input, transcript object and the words with earlier text if asked."""
    _, _, replay = _rules()
    sot = int(be.model.generation_config.decoder_start_token_id)
    tok = be.proc.tokenizer
    out = []
    for rec in bench.load("dev"):
        wav, _ = sf.read(bench.AUDIO / "dev" / f"{rec['recording']}.wav", dtype="float32")
        _, windows = replay(be, wav)
        for wi, w in enumerate(windows):
            seq = w["seq"]
            n_prompt = int(np.where(seq == sot)[0][0])
            if need_prompt and n_prompt < 12:
                continue
            prompt = seq[:n_prompt]
            tr = be._sequence(prompt, seq[n_prompt:], tok.decode(prompt[1:].tolist(), skip_special_tokens=True).strip() if n_prompt else None, "model")
            if tr.words:
                out.append(dict(recording=rec["recording"], window=wi, features=w["features"], tr=tr))
            if len(out) >= n:
                return out
    return out


def primary_scores(be, win, silence, words, batch=8):
    """phi_A, phi_B, phi_C, d_A, d_B, d_C (primary operators) of the given words of one window."""
    tr = win["tr"]
    enc = {"real": be.encode(features=win["features"]), "silence": be.encode(features=silence)}
    toks_all = sorted(t for w in words for t in w["toks"])
    where = {t: i for i, t in enumerate(toks_all)}
    items, keys = {}, {}
    for wi, w in enumerate(words):
        for coal in game.COALITIONS:
            has_b, has_c = "B" in coal, "C" in coal
            key = ("full", has_b) if has_c else ("word", has_b, wi)
            if key not in items:
                items[key] = game.coalition_input(tr.ids, tr.keep, tr.n_prompt, toks_all if has_c else w["toks"], has_b, has_c, "delete")
            keys[(wi, coal)] = ("real" if "A" in coal else "silence", key)
    got = {}
    for e in ("real", "silence"):
        ks = sorted({k for (ee, k) in keys.values() if ee == e}, key=str)
        for k, r in zip(ks, game.score(be.model, enc[e], [items[k] for k in ks], be.eot, batch=batch), strict=True):
            got[(e, k)] = r
    rows = []
    for wi, w in enumerate(words):
        S = {}
        for coal in game.COALITIONS:
            e, k = keys[(wi, coal)]
            s = got[(e, k)]
            S[coal] = float(s[[where[t] for t in w["toks"]]].sum()) if k[0] == "full" else float(s.sum())
        g = game.shapley(S)
        rows.append({k: g[k] for k in ("phi_A", "phi_B", "phi_C", "d_A", "d_B", "d_C")})
    return rows


def _spearman(a, b):
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic)


def _reinit(module, gen):
    for p in module.parameters(recurse=True):
        if p.dim() > 1:
            torch.nn.init.trunc_normal_(p, mean=0.0, std=0.02, a=-0.04, b=0.04, generator=gen)
        elif p.dim() == 1:
            torch.nn.init.zeros_(p)
    for m in module.modules():
        if isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.ones_(m.weight)
            torch.nn.init.zeros_(m.bias)


def randomise(n=20):
    state, t0 = code_state(), time.time()
    be = _backend()
    silence = be.proc.feature_extractor(np.zeros(30 * SR, np.float32), sampling_rate=SR, return_tensors="pt").input_features.to(be.device)
    wins = _windows(be, n)
    words = [w["tr"].words for w in wins]
    ref = [primary_scores(be, w, silence, ws) for w, ws in zip(wins, words, strict=True)]
    flat = lambda rows, k: np.array([r[k] for rs in rows for r in rs])  # noqa: E731
    m = be.model.model
    steps = [(f"decoder.layers.{i}", m.decoder.layers[i]) for i in reversed(range(len(m.decoder.layers)))]
    steps += [("decoder.embed_tokens+embed_positions+layer_norm", torch.nn.ModuleList([m.decoder.embed_tokens, m.decoder.embed_positions, m.decoder.layer_norm]))]
    steps += [(f"encoder.layers.{i}", m.encoder.layers[i]) for i in reversed(range(len(m.encoder.layers)))]
    steps += [("encoder.conv+embed_positions+layer_norm", torch.nn.ModuleList([m.encoder.conv1, m.encoder.conv2, m.encoder.embed_positions, m.encoder.layer_norm]))]
    gen = torch.Generator(device=be.device).manual_seed(SEEDS["operators"])
    curve = []
    for name, mod in steps:
        with torch.no_grad():
            _reinit(mod, gen)
        rows = [primary_scores(be, w, silence, ws) for w, ws in zip(wins, words, strict=True)]
        entry = dict(step=name)
        for k in ("phi_A", "phi_B", "phi_C", "d_A", "d_B", "d_C"):
            a, b = flat(ref, k), flat(rows, k)
            entry[f"rho_{k}"] = _spearman(a, b)
            entry[f"rho_abs_{k}"] = _spearman(np.abs(a), np.abs(b))
        curve.append(entry)
        print(json.dumps(entry), flush=True)
    write_json(OUT / "randomise.json", dict(model=MODEL, n_windows=len(wins), n_words=int(sum(len(w) for w in words)), init=INIT,
                                            windows=[[w["recording"], w["window"]] for w in wins], curve=curve))
    provenance(OUT / "provenance__randomise.json", state, models={MODEL: REVISIONS[MODEL]}, seeds={"operators": SEEDS["operators"]},
               extra=dict(step="sanity randomise", n=n, wall_seconds=time.time() - t0))


@torch.no_grad()
def textmap(n=20, words_per_window=5):
    state, t0 = code_state(), time.time()
    be = _backend()
    wins = _windows(be, n, need_prompt=True)
    rng = np.random.default_rng(SEEDS["operators"])
    out = []
    for win in wins:
        tr = win["tr"]
        enc = be.encode(features=win["features"])
        ids, keep, n_prompt = np.asarray(tr.ids), np.asarray(tr.keep), int(tr.n_prompt)
        prompt_pos = np.arange(1, n_prompt)
        pick = sorted(rng.permutation(len(tr.words))[:words_per_window].tolist())

        def item(t, drop, ids=ids):
            kept = np.ones(len(ids), bool)
            kept[np.asarray(drop, np.int64)] = False
            new = np.cumsum(kept) - 1
            seq = ids[kept]
            return seq, new[t] - 1, np.zeros(len(seq), bool)

        for j in pick:
            w = tr.words[j]
            t = keep[np.asarray(w["toks"])] + 1
            first = [item(t, [])] + [item(t, [q]) for q in prompt_pos]
            r = [float(x.sum()) for x in game.score(be.model, enc, first, be.eot, batch=16)]
            s0, rise = r[0], np.array(r[1:]) - r[0]
            order = prompt_pos[np.argsort(-rise, kind="mergesort")]
            randoms = [rng.permutation(prompt_pos) for _ in range(N_RANDOM)]
            plan = []
            for q in FRACTIONS:
                k = int(round(q * len(prompt_pos)))
                plan += [("deletion", q, order[:k]), ("insertion", q, order[k:])]
                plan += [("deletion_random", q, rr[:k]) for rr in randoms] + [("insertion_random", q, rr[k:]) for rr in randoms]
            vals = [float(x.sum()) - s0 for x in game.score(be.model, enc, [item(t, d) for _, _, d in plan], be.eot, batch=16)]
            row = dict(recording=win["recording"], window=win["window"], word=w["word"], n_prompt=n_prompt, s0=s0)
            for name in ("deletion", "insertion", "deletion_random", "insertion_random"):
                row[name] = [float(np.mean([v for (nm, qq, _), v in zip(plan, vals, strict=True) if nm == name and qq == q])) for q in FRACTIONS]
            out.append(row)
        print(win["recording"], win["window"], len(pick), "words", flush=True)
    write_json(OUT / "textmap.json", dict(model=MODEL, fractions=FRACTIONS, n_random=N_RANDOM, words_per_window=words_per_window, words=out))
    provenance(OUT / "provenance__textmap.json", state, models={MODEL: REVISIONS[MODEL]}, seeds={"operators": SEEDS["operators"]},
               extra=dict(step="sanity textmap", n=n, wall_seconds=time.time() - t0))


def erase_sets(wav, grid, sets, n_iter=3):
    """Each set of patches erased together, by the WAYS operator (zero the patches' STFT bins and frames,
    resynthesise, n_iter alternating projections), one waveform per set."""
    from ways.erasure import istft, stft

    out = stft(wav).unsqueeze(0).repeat(len(sets), 1, 1)
    y = None
    for it in range(max(1, n_iter)):
        if it > 0:
            out = stft(y)
        for i, s in enumerate(sets):
            for b, t in s:
                lo, hi = grid.bins[b]
                f0, f1 = grid.frame_range(t)
                out[i, lo:hi, f0:f1] = 0
        y = istft(out, grid.n_samples)
    return y


@torch.no_grad()
def audiomap(n=20):
    from paper.study.common import LIBRISPEECH
    from ways.attribution import explain
    from ways.erasure import PatchGrid

    state, t0 = code_state(), time.time()
    be = _backend()
    rng = np.random.default_rng(SEEDS["operators"])
    utts = [u for r in bench.load("dev") for u in r["utterances"]]
    utts = [utts[i] for i in sorted(rng.choice(len(utts), n, replace=False))]
    out = []
    for u in utts:
        spk, ch, _ = u["uid"].split("-")
        wav, _ = sf.read(LIBRISPEECH / "test-clean" / spk / ch / f"{u['uid']}.flac", dtype="float32")
        att = explain(be, wav)
        tr = be.transcribe(wav)
        assert len(tr.keep) == len(att.pieces)
        grid = PatchGrid(len(wav), att.patch_s, att.n_bands)
        pats = grid.patches()
        x = torch.as_tensor(wav, device=be.device)
        base = be.surprisal(wav[None], tr)[0][0]
        for k in range(len(att.pieces)):
            d = np.nan_to_num(att.delta[k].reshape(-1), nan=-np.inf)
            order = [pats[i] for i in np.argsort(-d, kind="mergesort")]
            randoms = [[pats[i] for i in rng.permutation(len(pats))] for _ in range(N_RANDOM)]
            plan = []
            for q in AUDIO_FRACTIONS:
                m = int(round(q * len(pats)))
                plan += [("deletion", q, order[:m]), ("insertion", q, order[m:])]
                plan += [("deletion_random", q, r[:m]) for r in randoms] + [("insertion_random", q, r[m:]) for r in randoms]
            vals = []
            for c in range(0, len(plan), 12):
                ys = erase_sets(x, grid, [s for _, _, s in plan[c:c + 12]]).cpu().numpy()
                vals += (be.surprisal(ys, tr)[0][:, k] - float(base[k])).tolist()
            row = dict(uid=u["uid"], token=att.pieces[k])
            for name in ("deletion", "insertion", "deletion_random", "insertion_random"):
                row[name] = [float(np.mean([v for (nm, qq, _), v in zip(plan, vals, strict=True) if nm == name and qq == q])) for q in AUDIO_FRACTIONS]
            out.append(row)
        print(u["uid"], len(att.pieces), "tokens", flush=True)
    write_json(OUT / "audiomap.json", dict(model=MODEL, fractions=AUDIO_FRACTIONS, n_random=N_RANDOM, tokens=out))
    provenance(OUT / "provenance__audiomap.json", state, models={MODEL: REVISIONS[MODEL]}, seeds={"operators": SEEDS["operators"]},
               extra=dict(step="sanity audiomap", n=n, wall_seconds=time.time() - t0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["randomise", "textmap", "audiomap"])
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    t0 = time.time()
    {"randomise": randomise, "textmap": textmap, "audiomap": audiomap}[a.check](a.n)
    print(f"{time.time() - t0:.0f} s")
