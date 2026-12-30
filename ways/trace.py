"""Decoding traces: what a Whisper decoder read and wrote in each long-form window, so that one window
can be scored again exactly (teacher forcing, no decoding).

A trace is a JSON file in the schema "ways-trace/1":

  {
    "schema": "ways-trace/1",
    "model": "openai/whisper-base",          optional, the model that decoded
    "audio": "dictation.wav",                optional, the file it decoded
    "audio_sha256": "...",                   optional, SHA-256 of the file's 16 kHz float32 samples. When it
                                             is there, a replay on other audio is refused
    "audio_start_s": 0.0,                    optional, where the audio file given to WAYS starts in the
                                             trace's time line (default 0)
    "features": "file",                      optional, "file" or "window" (default "window"), see below
    "decoding": {...},                       optional, the decoding settings, kept as they are
    "windows": [
      {
        "start_s": 0.0, "end_s": 30.0,       the audio the window covers, seconds on the trace's time line
        "prompt_ids": [50361, ..., 50258, 50259, 50359],   or "prompt_text": "earlier text"
        "output_ids": [50364, 440, ...],     or "output_text": "what the decoder wrote"
        "temperature": 0.0,                  optional
        "model": "...",                      optional, overrides the trace's model for this window
        "timestamps": true                   optional, only with prompt_text, see below
        ... any other key (compression_ratio, avg_logprob, no_speech_prob, kept, skipped, attempts) is kept
      }
    ]
  }

prompt_ids is everything the decoder read before its first output token: an optional
`<|startofprev|>` block holding the earlier text, then `<|startoftranscript|>` and the start tokens
(language, task, and `<|notimestamps|>` when the window was decoded without timestamps). output_ids is
what the decoder wrote, timestamp tokens included, with or without the end token. Ids are scored as
they are. prompt_text and output_text are a fallback for a decoder that logs only text: WAYS then
tokenises them with the scoring model's tokenizer, keeps the last 223 earlier-text tokens as Whisper
does, uses its own start tokens (in timestamp mode when "timestamps" is true) and says in its output
that the window was tokenised, because the tokens may differ from what the decoder saw. When a window
holds both ids and text, the ids are used.

"features" says how the decoder computed a window's log-mel input. "file" is transformers' long-form
mode, which WAYS itself uses: the whole file's features, cut to the window and padded with zeros to 30 s
(ways.backends.hf_whisper.FileFeatures). It needs the whole file. "window" computes the window's audio
alone, padded with digital silence to 30 s, as Whisper does with a short clip. Use it when only the
window's audio is at hand.

The single-window case format (one window per JSON file, with top-level prompt_ids, output_ids, an
optional window_in_session_s [start, end] and temperature, and the window's audio as its own file) is
read through `from_case`. Its ids may be JSON lists or strings that hold a JSON list.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "ways-trace/1"
CASE_FORMAT = "single-window case"
WINDOW_KEYS = ("start_s", "end_s", "prompt_ids", "prompt_text", "output_ids", "output_text", "temperature", "model", "timestamps")
MAX_WINDOW_S = 30.0
SR = 16000
EDGE_S = 0.02
"""A window may end up to this far past the end of the audio (the last frame of a file rounded up)."""


class TraceError(ValueError):
    """A trace that WAYS cannot read, with the reason."""


@dataclass
class Window:
    start_s: float
    end_s: float
    prompt_ids: list[int] | None = None
    prompt_text: str | None = None
    output_ids: list[int] | None = None
    output_text: str | None = None
    temperature: float | None = None
    model: str | None = None
    timestamps: bool | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in WINDOW_KEYS if getattr(self, k) is not None}
        return {**d, **self.extra}


@dataclass
class Trace:
    windows: list[Window]
    model: str | None = None
    audio: str | None = None
    audio_start_s: float = 0.0
    features: str = "window"
    decoding: dict | None = None
    source_format: str = SCHEMA
    audio_sha256: str | None = None

    def check_audio(self, wav: np.ndarray) -> None:
        """Refuse audio that is not the one the trace was made from, when the trace records its hash."""
        if self.audio_sha256 is not None and audio_hash(wav) != self.audio_sha256:
            raise TraceError("this audio is not the file the trace was decoded from (its audio_sha256 differs). "
                             "Give the same file, or remove audio_sha256 from the trace to score it anyway.")

    def window(self, n: int) -> Window:
        if not 0 <= n < len(self.windows):
            raise TraceError(f"window {n} is not in this trace, which has windows 0 to {len(self.windows) - 1}")
        return self.windows[n]

    def span(self, n: int, duration_s: float) -> tuple[float, float]:
        """Window n's start and end in the audio file given to WAYS, in seconds. A window may run past the
        end of the audio by up to EDGE_S and is then cut there (in "file" mode at the file's last full
        10 ms frame, where long-form decoding ends). The window of a single-window case ends where its
        own audio ends."""
        w = self.window(n)
        a, b = w.start_s - self.audio_start_s, w.end_s - self.audio_start_s
        if self.source_format == CASE_FORMAT:
            b = min(b, duration_s)
        if a < -1e-9 or a >= duration_s:
            raise TraceError(f"window {n} starts at {w.start_s:g} s, which is not inside the audio ({self.audio_start_s:g} to "
                             f"{self.audio_start_s + duration_s:g} s on the trace's time line). Give the file the trace was made from, "
                             "or set audio_start_s.")
        if b > duration_s + EDGE_S:
            raise TraceError(f"window {n} ends at {w.end_s:g} s, after the end of the audio at {self.audio_start_s + duration_s:g} s")
        last = duration_s
        if self.features == "file":
            last = (int(round(duration_s * SR)) // 160) * 160 / SR
        return max(a, 0.0), min(b, last)

    def to_dict(self) -> dict:
        d = dict(schema=SCHEMA)
        for k in ("model", "audio"):
            if getattr(self, k) is not None:
                d[k] = getattr(self, k)
        if self.audio_sha256 is not None:
            d["audio_sha256"] = self.audio_sha256
        d.update(audio_start_s=self.audio_start_s, features=self.features)
        if self.decoding is not None:
            d["decoding"] = self.decoding
        d["windows"] = [w.to_dict() for w in self.windows]
        return d

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8")


def _ids(value, where):
    if isinstance(value, str):
        raise TraceError(f"{where} is a string. A {SCHEMA} trace holds token ids as a JSON list of integers.")
    if not isinstance(value, list) or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value):
        raise TraceError(f"{where} is not a list of non-negative integers")
    return [int(v) for v in value]


def _number(value, where, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise TraceError(f"{where} is not a number")
    return float(value)


def _window(d, i) -> Window:
    where = f"window {i}"
    if not isinstance(d, dict):
        raise TraceError(f"{where} is not a JSON object")
    for k in ("start_s", "end_s"):
        if k not in d:
            raise TraceError(f"{where} has no {k}")
    a, b = _number(d["start_s"], f"{where} start_s"), _number(d["end_s"], f"{where} end_s")
    if a < 0 or b <= a:
        raise TraceError(f"{where} runs from {a:g} to {b:g} s, which is not a stretch of audio")
    if b - a > MAX_WINDOW_S + EDGE_S:
        raise TraceError(f"{where} is {b - a:.2f} s long. A Whisper window holds at most {MAX_WINDOW_S:g} s.")
    w = Window(start_s=a, end_s=b, temperature=_number(d.get("temperature"), f"{where} temperature", allow_none=True))
    if d.get("prompt_ids") is not None:
        w.prompt_ids = _ids(d["prompt_ids"], f"{where} prompt_ids")
    if d.get("output_ids") is not None:
        w.output_ids = _ids(d["output_ids"], f"{where} output_ids")
    for k in ("prompt_text", "output_text", "model"):
        if d.get(k) is not None:
            if not isinstance(d[k], str):
                raise TraceError(f"{where} {k} is not a string")
            setattr(w, k, d[k])
    if w.output_ids is None and not (w.output_text or "").strip():
        raise TraceError(f"{where} has neither output_ids nor output_text")
    if d.get("timestamps") is not None:
        if not isinstance(d["timestamps"], bool):
            raise TraceError(f"{where} timestamps is not true or false")
        w.timestamps = d["timestamps"]
    w.extra = {k: v for k, v in d.items() if k not in WINDOW_KEYS}
    return w


def from_dict(d: dict) -> Trace:
    """A trace from its JSON object: the ways-trace/1 schema, or the single-window case format."""
    if not isinstance(d, dict):
        raise TraceError("a trace is a JSON object")
    if "schema" not in d:
        if "output_ids" in d or "output_text" in d:
            return from_case(d)
        raise TraceError(f"this JSON has no \"schema\" key and is not a single-window case. A trace starts with \"schema\": \"{SCHEMA}\".")
    if d["schema"] != SCHEMA:
        raise TraceError(f"unsupported trace schema {d['schema']!r}. This version of WAYS reads {SCHEMA!r}.")
    ws = d.get("windows")
    if not isinstance(ws, list) or not ws:
        raise TraceError("the trace has no windows (a non-empty list under \"windows\")")
    features = d.get("features", "window")
    if features not in ("file", "window"):
        raise TraceError(f"features is {features!r}, not \"file\" or \"window\"")
    for k in ("model", "audio", "audio_sha256"):
        if d.get(k) is not None and not isinstance(d[k], str):
            raise TraceError(f"{k} is not a string")
    if d.get("decoding") is not None and not isinstance(d["decoding"], dict):
        raise TraceError("decoding is not a JSON object")
    return Trace(windows=[_window(w, i) for i, w in enumerate(ws)], model=d.get("model"), audio=d.get("audio"),
                 audio_start_s=_number(d.get("audio_start_s", 0.0), "audio_start_s"), features=features, decoding=d.get("decoding"),
                 audio_sha256=d.get("audio_sha256"))


def _listish(value, key):
    """A case's ids: a JSON list, or a string that holds one."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            raise TraceError(f"the case's {key} is a string that does not hold a JSON list") from None
    return value


def from_case(d: dict) -> Trace:
    """The adapter for the single-window case format: one decoding window per JSON file, whose audio file
    is the window itself (so the window starts where the audio starts).

    Read: prompt_ids (or earlier_text), output_ids (or output_text), temperature, model, decoding, and
    window_in_session_s [start, end] for the window's place in the session it came from. Without
    window_in_session_s the window starts at 0 and its end must be given by the audio, so the adapter
    sets it to 30 s and the replay cuts it at the end of the audio."""
    if not isinstance(d, dict):
        raise TraceError("a case is a JSON object")
    span = d.get("window_in_session_s", [0.0, MAX_WINDOW_S])
    if not isinstance(span, list) or len(span) != 2:
        raise TraceError("the case's window_in_session_s is not [start, end]")
    a, b = _number(span[0], "window_in_session_s start"), _number(span[1], "window_in_session_s end")
    w = dict(start_s=a, end_s=b, temperature=d.get("temperature"))
    if d.get("prompt_ids") is not None:
        w["prompt_ids"] = _listish(d["prompt_ids"], "prompt_ids")
    elif d.get("earlier_text") is not None:
        w["prompt_text"] = d["earlier_text"]
    if d.get("output_ids") is not None:
        w["output_ids"] = _listish(d["output_ids"], "output_ids")
    elif d.get("output_text") is not None:
        w["output_text"] = d["output_text"]
    model = d.get("model") if isinstance(d.get("model"), str) else None
    decoding = d.get("decoding") if isinstance(d.get("decoding"), dict) else None
    return Trace(windows=[_window(w, 0)], model=model, audio_start_s=a, features="window", decoding=decoding, source_format=CASE_FORMAT)


def load(path) -> Trace:
    """Read a trace file (either format). Raises TraceError with the reason when it cannot."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise TraceError(f"{path} is not valid JSON: {e}") from None
    return from_dict(d)


def audio_hash(wav: np.ndarray) -> str:
    """SHA-256 of the 16 kHz float32 samples, as WAYS reads the file."""
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(wav, np.float32).tobytes()).hexdigest()


def from_long_form(lf, model: str | None = None, audio: str | None = None, wav: np.ndarray | None = None) -> Trace:
    """The trace of a WAYS long-form decode (WhisperBackend.decode_windows), in features "file" mode. With
    `wav`, the trace records audio_sha256, and a replay on other audio is refused."""
    ws = []
    for w in lf.windows:
        extra = dict(compression_ratio=w.compression_ratio, avg_logprob=w.avg_logprob, no_speech_prob=w.no_speech_prob, kept=w.kept,
                     skipped=w.skipped, segments=w.segments, attempts=w.attempts)
        ws.append(Window(start_s=w.start_s, end_s=w.end_s, prompt_ids=list(w.prompt_ids), output_ids=list(w.output_ids),
                         temperature=w.temperature, extra=extra))
    return Trace(windows=ws, model=model, audio=audio, features="file", decoding=dict(lf.settings),
                 audio_sha256=None if wav is None else audio_hash(wav))


def window_transcript(backend, window: Window, wav: np.ndarray | None = None):
    """The Transcript that replays a window, and a note of how it was built: prompt_from and output_from
    ("ids" or "text"), tokenised (which of them WAYS tokenised) and prompt_tokens (the decoder inputs
    before the first output token).

    Ids are used as they are (backend.transcript_from_ids). Text is tokenised by the backend, behind its
    own start tokens, and the note says so."""
    note = dict(prompt_from="ids" if window.prompt_ids is not None else ("text" if window.prompt_text else "none"),
                output_from="ids" if window.output_ids is not None else "text")
    if window.output_ids is not None and window.prompt_ids is not None:
        note["prompt_tokens"] = len(window.prompt_ids)
        return backend.transcript_from_ids(window.prompt_ids, window.output_ids, wav=wav), note
    if not hasattr(backend, "prompt_ids"):
        raise TraceError(f"the {backend.name} backend cannot replay a Whisper decoding trace")
    prompt, _ = backend.prompt_ids(window.prompt_text) if window.prompt_ids is None else (np.asarray(window.prompt_ids), None)
    if window.prompt_ids is None:
        start = list(backend.start_tokens())
        stamped = window.timestamps
        if stamped is None and window.output_ids is not None:
            stamped = any(int(t) >= backend.special_ids()["timestamp_begin"] for t in window.output_ids)
        if stamped:
            start = start[:-1]
        prompt = np.concatenate([prompt, start]).astype(np.int64)
    if window.output_ids is not None:
        out = list(window.output_ids)
    else:
        tok = backend.proc.tokenizer
        out = list(tok.encode(" " + window.output_text.strip(), add_special_tokens=False)) + [int(backend.eot)]
    note["tokenised"] = [k for k in ("prompt", "output") if note[f"{k}_from"] == "text"]
    note["prompt_tokens"] = len(prompt)
    return backend.transcript_from_ids(prompt, out, wav=wav), note


def timestamp_tokens(backend, window: Window, offset_s: float = 0.0) -> list[dict]:
    """The timestamp tokens of a window's output ids: position k in output_ids, the id, and the time it
    stands for in seconds on the time line of the audio given to WAYS (window start plus 0.02 s per step)."""
    if window.output_ids is None:
        return []
    begin = backend.special_ids()["timestamp_begin"]
    return [dict(k=k, id=int(t), s=round(offset_s + (int(t) - begin) * 0.02, 3)) for k, t in enumerate(window.output_ids) if int(t) >= begin]


def word_segments(tr, n_prompt_in: int, stamps: list[dict]) -> list[tuple[float | None, float | None]]:
    """For each word of tr, the times of the timestamp tokens around it: the last one before its first
    token and the first one after its last token (None where there is none). n_prompt_in is the length of
    the prompt ids, so output position k is sequence position n_prompt_in + k."""
    pos = [(s["k"] + n_prompt_in, s["s"]) for s in stamps]
    out = []
    for w in tr.group_words():
        first, last = int(tr.keep[w["toks"][0]]) + 1, int(tr.keep[w["toks"][-1]]) + 1
        before = [s for p, s in pos if p < first]
        after = [s for p, s in pos if p > last]
        out.append((before[-1] if before else None, after[0] if after else None))
    return out


def replay_features(backend, trace: Trace, wav: np.ndarray, start_s: float, end_s: float):
    """The context in which a window of `wav` is scored: in features "file" mode, the whole file's features
    as long-form decoding computed them (FileFeatures). In "window" mode, the backend's own features."""
    from contextlib import nullcontext

    trace.check_audio(wav)
    if trace.features != "file":
        return nullcontext()
    if not hasattr(backend, "span_features"):
        raise TraceError(f"the {backend.name} backend cannot compute a window's features from the whole file")
    from .backends.hf_whisper import HOP, FileFeatures

    fa, fb = int(round(start_s * SR / HOP)), int(round(end_s * SR / HOP))
    if abs(start_s * SR / HOP - fa) > 1e-6 or (abs(end_s * SR / HOP - fb) > 1e-6 and fb < len(wav) // HOP):
        raise TraceError(f"a trace in features \"file\" mode holds windows on 10 ms frames, and {start_s:g} to {end_s:g} s is not")
    fb = min(fb, len(wav) // HOP)
    if min(int(round(end_s * SR)), len(wav)) != min(fb * HOP, len(wav)):
        raise TraceError(f"the window {start_s:g} to {end_s:g} s does not end on the file's last frame")
    return backend.span_features(FileFeatures(backend.proc.feature_extractor, wav, fa, fb))
