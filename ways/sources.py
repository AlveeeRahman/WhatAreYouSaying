"""Word sources: how much a word's probability depends on the audio, on the earlier text and on the
words the transcript wrote before it in the same window.

A word's surprisal S_w is the sum of its tokens' teacher-forced surprisals over the full vocabulary, on
the decoder input of the scoring pass (the reference). Each source is taken away on its own while the
other two stay as the decoder saw them, and the result is the rise in nats:

  d_audio      S_w with the audio replaced by digital silence of the same length, minus S_w
  d_prev_text  S_w with the <|startofprev|> block deleted, minus S_w (None when there was no earlier text)
  d_own_text   S_w with every transcript token between the context that predicted the window's first
               text token and the word deleted, minus S_w: the word scored as the first thing written

A positive value means the source made the word more likely. A source is deleted, not masked: Whisper's
decoder has learned position embeddings, so a masked block would still show its length in the positions
after it. The tokens that stay keep their ids and their order.

prev_text_map deletes one earlier-text token at a time and never <|startofprev|>: map[w, j] is S_w
without earlier-text token j, minus S_w.

Every pass goes through backend.score_sequences, the reference included, so each difference compares
two passes of the same kind. For W words that is two encoder passes and W + 3 decoder sequences (W + 2
without earlier text), plus one per earlier-text token for the map. The method and the reasons are in
docs/dev/v1.0-report.md, "Fix 3 outline".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backends import Transcript


@dataclass
class WordSources:
    """words: one dict per word with word, toks (indices into the transcript's scored tokens), t0 and
    t1 when timed, surprisal, d_audio, d_prev_text and d_own_text (nats). prev_text_map is [words,
    earlier-text tokens] or None, prev_text_pieces the earlier-text tokens it is laid out over.
    n_encoder and n_decoder count the passes."""
    words: list[dict]
    prev_text_map: np.ndarray | None = None
    prev_text_pieces: list[str] | None = None
    n_encoder: int = 0
    n_decoder: int = 0


def context_length(tr: Transcript) -> int:
    """The number of decoder inputs up to the position whose output is the first transcript token: the
    earlier text and the start tokens (and, in Whisper's timestamp mode, the opening timestamp)."""
    return int(tr.keep[0]) + 1


def without_prompt(tr: Transcript) -> tuple[np.ndarray, np.ndarray]:
    """The decoder input with the earlier-text block deleted, and the positions of the scored tokens in it."""
    n = int(tr.n_prompt)
    return np.asarray(tr.ids)[n:], np.asarray(tr.keep) - n


def without_prompt_token(tr: Transcript, j: int) -> tuple[np.ndarray, np.ndarray]:
    """The decoder input with earlier-text token j deleted (1 <= j < n_prompt)."""
    if not 1 <= j < int(tr.n_prompt):
        raise ValueError(f"position {j} is not an earlier-text token")
    return np.delete(np.asarray(tr.ids), j), np.asarray(tr.keep) - 1


def word_alone(tr: Transcript, toks: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The decoder input for one word with the window's earlier transcript tokens deleted: the context
    that predicted the first transcript token, then the word's own tokens. Returns the sequence and the
    positions that score the word's tokens."""
    ids, keep = np.asarray(tr.ids), np.asarray(tr.keep)
    c = context_length(tr)
    a, b = int(keep[toks[0]]) + 1, int(keep[toks[-1]]) + 1
    return np.concatenate([ids[:c], ids[a:b + 1]]), np.array([c + int(keep[k]) - a for k in toks], np.int64)


def word_sources(backend, tr: Transcript, wav: np.ndarray | None = None, features=None, silence=None,
                 prev_text_map: bool = False, batch: int = 8) -> WordSources:
    """The three sources of every word of `tr` (see the module docstring).

    wav is the clip the transcript is scored on. A Whisper caller can give ready log-mel `features`
    instead, with `silence`, the features of digital silence. prev_text_map adds the map over the
    earlier-text tokens (Whisper with earlier text only)."""
    if not getattr(backend, "supports_surprisal", False) or not hasattr(backend, "score_sequences"):
        raise ValueError(f"the {backend.name} backend only returns text, so it cannot measure where a word's support "
                         "comes from. Word sources need a white-box backend (hf-whisper or hf-moonshine).")
    n = int(tr.n_prompt)
    if prev_text_map and n < 2:
        raise ValueError("the earlier-text map needs earlier text")
    words = [dict(w) for w in tr.group_words()]
    if not words:
        return WordSources(words=[])
    keep = np.asarray(tr.keep)
    if features is None:
        enc, enc0 = backend.encode(wav), backend.encode(np.zeros_like(np.asarray(wav, np.float32)))
    else:
        if silence is None:
            raise ValueError("give the features of digital silence with the features")
        enc, enc0 = backend.encode(features=features), backend.encode(features=silence)
    seqs, poss = [np.asarray(tr.ids)], [keep]
    if n:
        s, p = without_prompt(tr); seqs.append(s); poss.append(p)
    first_word = len(seqs)
    for w in words:
        s, p = word_alone(tr, w["toks"]); seqs.append(s); poss.append(p)
    first_map = len(seqs)
    if prev_text_map:
        for j in range(1, n):
            s, p = without_prompt_token(tr, j); seqs.append(s); poss.append(p)
    S = backend.score_sequences(enc, seqs, poss, batch=batch)
    silent = backend.score_sequences(enc0, seqs[:1], poss[:1], batch=batch)[0]
    ref = S[0]
    rows = []
    for wi, w in enumerate(words):
        t = np.asarray(w["toks"])
        s_w = float(ref[t].sum())
        w.update(surprisal=s_w, d_audio=float(silent[t].sum()) - s_w, d_prev_text=float(S[1][t].sum()) - s_w if n else None,
                 d_own_text=float(S[first_word + wi].sum()) - s_w)
        if prev_text_map:
            rows.append([float(S[first_map + j][t].sum()) - s_w for j in range(n - 1)])
    out = WordSources(words=words, n_encoder=2, n_decoder=len(seqs) + 1)
    if prev_text_map:
        out.prev_text_map = np.asarray(rows, np.float32)
        out.prev_text_pieces = [backend.proc.tokenizer.decode([int(i)]) for i in np.asarray(tr.ids)[1:n]]
    return out
