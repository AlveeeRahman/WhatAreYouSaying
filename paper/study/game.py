"""The three-source game of a word (paper/design.md, sections 2 and 3).

Sources: A the window's audio, B the earlier-text block, C the window's transcript tokens before the
word. Every one of the 8 coalitions is a teacher-forced pass of the same scorer, and every removal
operator only changes the decoder input (B, C) or the encoder input (A).

Text operators for B and C:
  delete  the tokens are removed and later positions shift (WAYS 1.0.0's word sources)
  filler  each token becomes FILLER (a single space), positions kept. B keeps <|startofprev|>.
  mask    the tokens stay and the attention mask hides them as keys from every position. For C, the one
          hidden position that predicts the word's first token would still read its own token through
          the residual stream, so that position's token becomes FILLER.
Audio operators for A: silence (log-mel of 30 s of zeros), noise (pink noise at the recording's speech
RMS, seeded per window), other (30 s of another recording of the same split by another speaker,
seeded per window).

The scorer runs the decoder with eager attention, a float32 log-softmax over the full vocabulary and
the same decoder attention mask layout for every coalition (all ones except hidden keys).
"""
from __future__ import annotations

import itertools
import math
import zlib

import numpy as np

SOURCES = ("A", "B", "C")
COALITIONS = tuple(frozenset(c) for r in range(4) for c in itertools.combinations(SOURCES, r))
FULL = frozenset(SOURCES)
VARIANTS = {"primary": ("silence", "delete"), "noise": ("noise", "delete"), "other": ("other", "delete"),
            "filler": ("silence", "filler"), "mask": ("silence", "mask")}
FILLER = 220


def name(coalition) -> str:
    return "".join(s for s in SOURCES if s in coalition) or "none"


def coalition_input(ids, keep, n_prompt, toks, has_b, has_c, op, filler=FILLER):
    """Decoder input for one word with only the text sources in the coalition. Returns the sequence, the
    positions whose outputs score the word's tokens, and the hidden-key flags. With C present the whole
    window is kept (so one pass scores every word); with C absent the sequence ends at the word."""
    ids, keep = np.asarray(ids, np.int64), np.asarray(keep, np.int64)
    t = keep[np.asarray(toks)] + 1
    c, a = int(keep[0]) + 1, int(t[0])
    end = len(ids) if has_c else int(t[-1]) + 1
    tok, hide, drop = ids[:end].copy(), np.zeros(end, bool), np.zeros(end, bool)
    if not has_c and a > c:
        if op == "delete":
            drop[c:a] = True
        elif op == "filler":
            tok[c:a] = filler
        elif op == "mask":
            hide[c:a] = True
            tok[a - 1] = filler
        else:
            raise ValueError(op)
    if not has_b and n_prompt:
        if op == "delete":
            drop[:n_prompt] = True
        elif op == "filler":
            tok[1:n_prompt] = filler
        elif op == "mask":
            hide[:n_prompt] = True
        else:
            raise ValueError(op)
    kept = ~drop
    new = np.cumsum(kept) - 1
    return tok[kept], new[t] - 1, hide[kept]


def score(model, enc, items, eot, batch=8, entropy=False):
    """items: (seq, positions, hidden) triples. Returns, per item, the surprisal at the positions (and the
    full-vocabulary entropy there when entropy=True), float32, eager attention. torch is imported here, so
    the analysis code that only needs shapley() runs without it."""
    import torch

    with torch.no_grad():
        return _score(torch, model, enc, items, eot, batch, entropy)


def _score(torch, model, enc, items, eot, batch, entropy):
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    dev = enc.device
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        L = max(len(items[i][0]) for i in idx) - 1
        ids = torch.full((len(idx), L), eot, dtype=torch.long, device=dev)
        am = torch.ones((len(idx), L), dtype=torch.long, device=dev)
        for r, i in enumerate(idx):
            seq, _, hide = items[i]
            ids[r, :len(seq) - 1] = torch.as_tensor(seq[:-1], device=dev)
            am[r, :len(seq) - 1] = torch.as_tensor((~hide[:-1]).astype(np.int64), device=dev)
        logits = model(encoder_outputs=(enc.expand(len(idx), -1, -1),), decoder_input_ids=ids, decoder_attention_mask=am,
                       use_cache=False).logits
        for r, i in enumerate(idx):
            seq, pos, _ = items[i]
            p = torch.as_tensor(np.asarray(pos, np.int64), device=dev)
            lp = torch.log_softmax(logits[r, p].float(), -1)
            tgt = torch.as_tensor(np.asarray(seq, np.int64)[np.asarray(pos, np.int64) + 1], device=dev)
            s_ = (-lp[torch.arange(len(p), device=dev), tgt]).cpu().numpy()
            if not np.isfinite(s_).all():
                raise FloatingPointError("non-finite surprisal")
            if entropy:
                h = (-(lp.exp() * lp).sum(-1)).cpu().numpy()
                out[i] = (s_, h)
            else:
                out[i] = s_
    return out


def shapley(S: dict) -> dict:
    """Exact Shapley values, pairwise Shapley interaction indices and leave-one-out rises from the
    surprisal of the 8 coalitions (keys: frozensets of SOURCES)."""
    v = {T: S[frozenset()] - S[T] for T in COALITIONS}
    out = {}
    for i in SOURCES:
        rest = [x for x in SOURCES if x != i]
        out[f"phi_{i}"] = sum(math.factorial(len(T)) * math.factorial(len(SOURCES) - len(T) - 1) / math.factorial(len(SOURCES))
                              * (v[frozenset(T) | {i}] - v[frozenset(T)]) for r in range(len(rest) + 1) for T in itertools.combinations(rest, r))
    for i, j in itertools.combinations(SOURCES, 2):
        k = next(x for x in SOURCES if x not in (i, j))
        d = [v[T | {i, j}] - v[T | {i}] - v[T | {j}] + v[T] for T in (frozenset(), frozenset({k}))]
        out[f"I_{i}{j}"] = 0.5 * (d[0] + d[1])
    for i in SOURCES:
        out[f"d_{i}"] = S[FULL - {i}] - S[FULL]
    out["total"] = v[FULL]
    return out


def compression_ratio(text: str) -> float:
    """openai/whisper's utils.compression_ratio."""
    b = text.encode("utf-8")
    return len(b) / len(zlib.compress(b)) if b else 0.0
