"""A whole-file scan: word sources for every long-form window, and the words ranked by how much more
their probability rests on the earlier text than on the audio.

For each window of a decoding trace (WAYS' own long-form decode, or a trace from another decoder), the
window is replayed exactly (ways.trace) and ways.sources.word_sources measures each word's d_audio and
d_prev_text: the rise in surprisal, in nats, when the audio is replaced by digital silence and when the
earlier text is deleted. The ranking score of a word is

  score = d_prev_text - d_audio

with d_prev_text taken as 0 in a window that has no earlier text. A word scores high when deleting the
earlier text costs it more than silencing the audio does: the decoder wrote it from what came before
rather than from what it heard. Words are ranked from the highest score down.

The ranking is reference-free: it needs no correct transcript, and it does not decide whether a word is
wrong. It is a list of words to check first. A word the speaker repeats from earlier can score high and
be right, and an invented word that the decoder took from its own earlier words in the window (d_own_text)
rather than from the earlier text need not score high.

Long-form decoding throws away the output after a window's last complete segment and decodes that audio
again in the next window. Such words are scored too, with in_transcript false, and are left out of the
ranking so no audio is ranked twice.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .attribution import cut
from .sources import word_sources
from .trace import SR, Trace, replay_features, timestamp_tokens, window_transcript, word_segments

SCORE = "d_prev_text - d_audio (nats), with d_prev_text = 0 in a window without earlier text"
COLUMNS = ("rank", "window", "word", "start_s", "end_s", "score", "d_audio", "d_prev_text", "d_own_text", "surprisal", "temperature")


@dataclass
class Scan:
    """ranked: the words in the transcript, highest score first, each with a rank. dropped: the words of
    the output long-form decoding threw away. windows: one note per window (its span on the trace's time
    line, temperature, how it was replayed, or why it was not). A word's start_s and end_s are the times
    of the timestamp tokens around it, in seconds of the audio file given to the scan."""
    ranked: list[dict]
    dropped: list[dict]
    windows: list[dict]


def scan(backend, wav: np.ndarray, trace: Trace, log=None) -> Scan:
    """Word sources over every window of `trace` on `wav` (the file the trace was made from), ranked by
    the score in the module docstring."""
    wav = np.asarray(wav, np.float32)
    dur = len(wav) / SR
    rows, notes = [], []
    for i, w in enumerate(trace.windows):
        note = dict(window=i, start_s=w.start_s, end_s=w.end_s, temperature=w.temperature)
        if w.extra.get("skipped"):
            notes.append(dict(note, scored=False, reason="skipped as silence by the decoder"))
            continue
        start, end = trace.span(i, dur)
        span, _ = cut(wav, start, end)
        try:
            with replay_features(backend, trace, wav, start, end):
                tr, how = window_transcript(backend, w)
                ws = word_sources(backend, tr, wav=span)
        except ValueError as e:
            if "no text token" not in str(e):
                raise
            notes.append(dict(note, scored=False, reason="no text token in the output"))
            continue
        n_in = how["prompt_tokens"]
        kept = w.extra.get("kept")
        stamps = timestamp_tokens(backend, w, offset_s=start) if w.output_ids is not None else []
        segs = word_segments(tr, n_in, stamps)
        for word, (t0, t1) in zip(ws.words, segs, strict=True):
            last = int(tr.keep[word["toks"][-1]]) + 1 - n_in
            prev = word["d_prev_text"]
            rows.append(dict(window=i, word=word["word"], start_s=t0, end_s=t1, score=(prev or 0.0) - word["d_audio"],
                             d_audio=word["d_audio"], d_prev_text=prev, d_own_text=word["d_own_text"], surprisal=word["surprisal"],
                             temperature=w.temperature, in_transcript=kept is None or last < int(kept)))
        notes.append(dict(note, scored=True, words=len(ws.words), earlier_text_tokens=int(tr.n_prompt), **how))
        if log:
            log(f"  window {i}: {start:.2f} to {end:.2f} s of the audio, {len(ws.words)} words")
    ranked = sorted((r for r in rows if r["in_transcript"]), key=lambda r: -r["score"])
    for k, r in enumerate(ranked, 1):
        r["rank"] = k
    return Scan(ranked=ranked, dropped=[r for r in rows if not r["in_transcript"]], windows=notes)


def precision_at_k(ranked: list[dict], is_target, k: int) -> float:
    """The share of the first k ranked words for which is_target(row) is true."""
    top = ranked[:k]
    return sum(bool(is_target(r)) for r in top) / max(len(top), 1)


def write(result: Scan, out_stem, meta: dict) -> tuple[Path, Path]:
    """<stem>_scan.csv (the ranked words) and <stem>_scan.json (the same, the dropped words, the windows
    and meta)."""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = Path(f"{out_stem}_scan.csv"), Path(f"{out_stem}_scan.json")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(COLUMNS)
        for r in result.ranked:
            wr.writerow(["" if r.get(c) is None else (f"{r[c]:.4f}" if isinstance(r[c], float) else r[c]) for c in COLUMNS])
    doc = dict(what="a reference-free ranking of words to check, not a hallucination detector", score=SCORE, **meta,
               windows=result.windows, words=result.ranked, dropped=result.dropped)
    json_path.write_text(json.dumps(doc, indent=1, default=float) + "\n", encoding="utf-8")
    return csv_path, json_path
