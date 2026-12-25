"""Per-token erasure attribution.

Notation. x is the waveform, y = (y_1 .. y_K) the model's own greedy transcript, and
S_k(x) = -log p(y_k | y_<k, x) the surprisal of token k under teacher forcing. For patch P of the
STFT grid, x\\P is the waveform with P erased (ways.erasure.erase).

  delta_k(P) = S_k(x\\P) - S_k(x)              nats; > 0 means P supported token k
  rel_k(P)   = delta_k(P) / S_k(x)             Li et al. (2016) eq. 1, relative change of the
                                               negative log-likelihood, sign chosen so that a
                                               supporting patch is positive
  flip_k(P)  = [argmax_v p(v | y_<k, x\\P) != y_k]   the token selection changes

A black-box backend has no S_k, so it is scored at word level by re-decoding x\\P and aligning the
new transcript to y with jiwer: changed_w(P) = 1 if word w is not inside an "equal" alignment chunk.
A word that is only punctuation has no normalised form, is not aligned, and is never marked changed.

Earlier text c (Whisper's prompt) enters every pass: S_k(x) above is then -log p(y_k | y_<k, c, x),
and only transcript tokens are scored. A given transcript is scored the same way as the model's own.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from . import erasure
from .backends import Backend, Transcript


@dataclass
class Attribution:
    """The erasure scores of one clip under one model.

    mode is "surprisal" (white box) or "selection" (black box). pieces are the scored units: tokens
    in surprisal mode, words in selection mode. times are seconds per unit when the backend gives
    timestamps. With K units, B bands and T patches in time: surprisal0 is [K] S_k(x) (zeros in
    selection mode), delta is [K, B, T] delta_k(P) (or the 0/1 word change), rel is [K, B, T]
    rel_k(P) (nan in selection mode) and flip is [K, B, T] bool.

    offset_s is where the scored stretch starts in the original file (0 for a whole clip). times and
    the words' t0 and t1 are seconds in the original file. The patch axis of delta counts from
    offset_s, so patch t is centred at offset_s + (t + 0.5) * patch_s. prev_text is the earlier text
    the decoder saw (after shortening), n_prompt_tokens its length in decoder tokens including
    <|startofprev|>, transcript_source "model" or "given", and stretch True when start or end was given.

    word_sources is None unless explain ran with word_sources=True (see ways.sources): one dict per word
    with its surprisal and the rise in nats when the audio, the earlier text or the window's earlier
    words are taken away. prev_text_map is then optionally [words, earlier-text tokens], laid out over
    prev_text_pieces.

    The fields after n_forward were added in 1.0.0. save() leaves out any of them that still holds its
    default, so a run without the 1.0.0 options writes the same file as 0.4.1.
    """
    model: str
    backend: str
    mode: str
    duration: float
    patch_s: float
    n_bands: int
    band_edges_hz: list[float]
    pieces: list[str]
    token_ids: list[int]
    times: list[float] | None
    surprisal0: np.ndarray
    delta: np.ndarray
    rel: np.ndarray
    flip: np.ndarray
    text: str
    words: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    n_forward: int = 0
    offset_s: float = 0.0
    prev_text: str | None = None
    n_prompt_tokens: int = 0
    transcript_source: str = "model"
    stretch: bool = False
    word_sources: list[dict] | None = None
    prev_text_map: np.ndarray | None = None
    prev_text_pieces: list[str] | None = None

    @property
    def n_t(self) -> int:
        return self.delta.shape[2]

    def save(self, path):
        arrays = ("surprisal0", "delta", "rel", "flip", "prev_text_map")
        meta = {k: v for k, v in asdict(self).items() if k not in arrays and not (k in _ADDED and v == _ADDED[k])}
        extra = {} if self.prev_text_map is None else dict(prev_text_map=np.asarray(self.prev_text_map, np.float32))
        np.savez_compressed(path, surprisal0=self.surprisal0.astype(np.float32), delta=self.delta.astype(np.float32),
                            rel=self.rel.astype(np.float32), flip=self.flip.astype(bool), meta=json.dumps(meta), **extra)

    @classmethod
    def load(cls, path) -> Attribution:
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        extra = dict(prev_text_map=z["prev_text_map"]) if "prev_text_map" in z.files else {}
        return cls(surprisal0=z["surprisal0"], delta=z["delta"], rel=z["rel"], flip=z["flip"], **meta, **extra)


_ADDED = dict(offset_s=0.0, prev_text=None, n_prompt_tokens=0, transcript_source="model", stretch=False, word_sources=None,
              prev_text_pieces=None)
"""The Attribution fields added in 1.0.0 and their defaults. save() drops a field that holds its default."""


def uses_added_options(att: Attribution) -> bool:
    """True when a run used an option added in 1.0.0: a stretch, earlier text, a given transcript or
    word sources. Only such a run gets the 1.0.0 keys in its summary."""
    return bool(att.stretch or att.prev_text is not None or att.transcript_source != "model" or att.word_sources is not None)


def explain(backend: Backend, wav: np.ndarray, patch_s: float = 0.1, n_bands: int = 8, batch: int = 64,
            transcript: Transcript | str | None = None, device: str | None = None, log=None,
            prev_text: str | None = None, start: float | None = None, end: float | None = None,
            word_sources: bool = False, prev_text_map: bool = False) -> Attribution:
    """Run the erasure test over every patch of the grid for one clip.

    transcript: None to score the model's own transcript, a string to score that text (tokenized with
    the model's tokenizer and teacher-forced, white-box backends only), or a ready Transcript, which
    carries its own earlier text.
    prev_text: earlier text the decoder reads before the transcript (hf-whisper only). It is used to
    decode the transcript and in every scoring pass, and is never scored itself.
    start, end: seconds of `wav` to score instead of the whole clip. Every time in the result is then
    a time in `wav`.
    word_sources: also measure, per word, the rise in surprisal when the audio, the earlier text or the
    window's earlier words are taken away (ways.sources, white-box backends). prev_text_map: with
    word_sources and earlier text, also the rise when each earlier-text token is taken away.
    """
    if prev_text_map and not word_sources:
        raise ValueError("the earlier-text map belongs to the word-sources mode. Ask for word sources as well.")
    if word_sources and not backend.supports_surprisal:
        raise ValueError(f"the {backend.name} backend only returns text, so it cannot measure where a word's support comes from. "
                         "Word sources need a white-box backend (hf-whisper or hf-moonshine).")
    t_start = time.time()
    wav, offset = cut(np.asarray(wav, np.float32), start, end)
    dev = device or getattr(backend, "device", None) or ("cuda" if torch.cuda.is_available() else "cpu")
    _check_length(backend, wav, stretch=start is not None or end is not None)
    grid = erasure.PatchGrid(len(wav), patch_s, n_bands)
    tr = _transcript(backend, wav, transcript, prev_text)
    if prev_text_map and int(tr.n_prompt) < 2:
        raise ValueError("the earlier-text map needs earlier text")
    x = torch.as_tensor(wav, device=dev)
    patches = grid.patches()
    K = tr.n_tokens
    if backend.supports_surprisal:
        mode = "surprisal"
        S0, _ = backend.surprisal(wav[None], tr)
        S0 = S0[0]
        delta = np.zeros((K, n_bands, grid.n_t), np.float32)
        flip = np.zeros((K, n_bands, grid.n_t), bool)
        yk = tr.token_ids()
        n_fwd = 1
        for i in range(0, len(patches), batch):
            chunk = patches[i:i + batch]
            xe = erasure.erase(x, grid, chunk).cpu().numpy()
            S, arg = backend.surprisal(xe, tr)
            n_fwd += len(chunk)
            for j, (b, t) in enumerate(chunk):
                delta[:, b, t] = S[j] - S0
                flip[:, b, t] = arg[j] != yk
            if log:
                log(f"  {backend.model_id}: {min(i + batch, len(patches))}/{len(patches)} patches")
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(S0[:, None, None] > 0, delta / S0[:, None, None], np.nan).astype(np.float32)
        pieces, ids, times = tr.pieces, [int(v) for v in yk], ((tr.times + offset if offset else tr.times).tolist() if tr.times is not None else None)
    else:
        import jiwer
        mode = "selection"
        words = [w["word"] for w in tr.group_words()]
        K = len(words)
        S0 = np.zeros(K, np.float32)
        delta = np.zeros((K, n_bands, grid.n_t), np.float32)
        normed = [_norm(w) for w in words]
        scored = np.array([i for i, w in enumerate(normed) if w], dtype=np.int64)
        ref = " ".join(normed[i] for i in scored)
        n_fwd = 1
        for i in range(0, len(patches), batch):
            chunk = patches[i:i + batch]
            xe = erasure.erase(x, grid, chunk).cpu().numpy()
            hyps = backend.transcribe_batch(xe)
            n_fwd += len(chunk)
            for j, (b, t) in enumerate(chunk):
                changed = np.zeros(K, bool)
                changed[scored] = True
                hyp = " ".join(n for n in (_norm(w["word"]) for w in hyps[j].group_words()) if n)
                if ref and hyp:
                    o = jiwer.process_words(ref, hyp)
                    for ch in o.alignments[0]:
                        if ch.type == "equal":
                            changed[scored[ch.ref_start_idx:ch.ref_end_idx]] = False
                delta[:, b, t] = changed
            if log:
                log(f"  {backend.model_id}: {min(i + batch, len(patches))}/{len(patches)} patches")
        flip = delta.astype(bool)
        rel = np.full_like(delta, np.nan)
        pieces, ids, times = [" " + w for w in words], list(range(K)), None
    ws = None
    if word_sources:
        from .sources import word_sources as measure

        ws = measure(backend, tr, wav=wav, prev_text_map=prev_text_map, batch=min(batch, 8))
        _shift_words(ws.words, offset)
        if log:
            log(f"  {backend.model_id}: word sources from {ws.n_encoder} encoder and {ws.n_decoder} decoder passes")
    att = Attribution(model=backend.model_id, backend=backend.name, mode=mode, duration=grid.duration,
                      patch_s=patch_s, n_bands=n_bands, band_edges_hz=grid.edges_hz.tolist(), pieces=pieces,
                      token_ids=ids, times=times, surprisal0=np.asarray(S0, np.float32), delta=delta, rel=rel,
                      flip=flip, text=tr.text, words=_shift_words(tr.group_words(), offset), seconds=time.time() - t_start,
                      n_forward=n_fwd, offset_s=offset, prev_text=tr.prev_text, n_prompt_tokens=int(tr.n_prompt),
                      transcript_source=tr.source, stretch=start is not None or end is not None,
                      word_sources=None if ws is None else ws.words, prev_text_map=None if ws is None else ws.prev_text_map,
                      prev_text_pieces=None if ws is None else ws.prev_text_pieces)
    return att


def prev_text_before(backend: Backend, wav: np.ndarray, start: float, log=None) -> str:
    """An earlier text for the stretch that starts `start` seconds into `wav`: the audio before `start`,
    transcribed on its own with Whisper's long-form decoding (see WhisperBackend.transcribe_long). A
    long-form run of the whole file can hold different text at `start`, because its windows need not
    begin there. The decoder keeps the last part of it (WhisperBackend.prompt_limit tokens)."""
    if not getattr(backend, "supports_prev_text", False) or not hasattr(backend, "transcribe_long"):
        backend.check_prev_text("x")
        raise ValueError(f"the {backend.name} backend cannot transcribe the audio before the stretch as long-form text")
    if start <= 0:
        raise ValueError("the stretch starts at 0 s, so there is no audio before it to take earlier text from")
    before = np.asarray(wav, np.float32)[:int(round(start * erasure.SR))]
    if log:
        log(f"  transcribing the {len(before) / erasure.SR:.1f} s before the stretch for the earlier text")
    return backend.transcribe_long(before)


def _transcript(backend, wav, transcript, prev_text):
    """The transcript to score: the model's own, the given text, or a ready Transcript."""
    if isinstance(transcript, str):
        return backend.transcript_from_text(transcript, prev_text=prev_text, wav=wav)
    if transcript is not None:
        if prev_text and not transcript.n_prompt:
            raise ValueError("this Transcript holds no earlier text. Build it with the earlier text "
                             "(backend.transcribe(wav, prev_text=...) or backend.transcript_from_text(text, prev_text=...)).")
        return transcript
    if prev_text:
        backend.check_prev_text(prev_text)
        return backend.transcribe(wav, prev_text=prev_text)
    return backend.transcribe(wav)


def _shift_words(words, offset):
    if offset:
        for w in words:
            for key in ("t0", "t1"):
                if key in w:
                    w[key] = float(w[key] + offset)
    return words


def cut(wav: np.ndarray, start: float | None = None, end: float | None = None) -> tuple[np.ndarray, float]:
    """The stretch [start, end) of wav in seconds, and its start. start defaults to 0, end to the end."""
    if start is None and end is None:
        return wav, 0.0
    dur = len(wav) / erasure.SR
    a = 0.0 if start is None else float(start)
    b = dur if end is None else float(end)
    if not 0 <= a < b <= dur + 1e-9:
        raise ValueError(f"the stretch {a:g} to {b:g} s does not lie inside the clip, which is {dur:.2f} s long")
    i0, i1 = int(round(a * erasure.SR)), min(int(round(b * erasure.SR)), len(wav))
    return wav[i0:i1], i0 / erasure.SR


def _check_length(backend, wav, stretch=False) -> None:
    """Refuse a clip longer than the model's input window, which the model would silently truncate. The
    message for a whole clip is the one 0.4.1 gave, so the original path's output is unchanged."""
    limit = getattr(backend, "max_seconds", None)
    if limit is not None and len(wav) > limit * erasure.SR:
        if not stretch:
            raise ValueError(f"{backend.model_id} reads at most {limit:g} s of audio and this clip is "
                             f"{len(wav) / erasure.SR:.1f} s. Cut it into shorter clips first.")
        raise ValueError(f"{backend.model_id} reads at most {limit:g} s of audio and this stretch is "
                         f"{len(wav) / erasure.SR:.1f} s. Give a shorter stretch with start and end.")


def _norm(s: str) -> str:
    import re
    s = s.lower().replace("—", " ").replace("–", " ")
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()
