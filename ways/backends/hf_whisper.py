"""Whisper (Hugging Face transformers) white-box backend.

Two attention implementations compute the same function, softmax(Q K^T / sqrt(d)) V. The "eager" one
does it in separate steps and returns the attention weights, which the token timestamps need, so
transcription uses it. The "sdpa" one calls torch's fused scaled-dot-product kernel, which never
builds the weight matrix. Scoring an erased clip needs only the logits, so `surprisal` uses the
fused kernel unless `fast_attention=False`. Same weights, same precision, same formula. The two
differ only in floating-point rounding order (see tests/test_fast_attention.py and
experiments/check_fast_attention.py).

Earlier text. Whisper's decoder reads earlier text as a prompt: `<|startofprev|>`, the text tokens,
then the usual start tokens and the transcript. `prev_text` builds that prompt with the processor's
`get_prompt_ids` and keeps its last `prompt_limit` text tokens (max_target_positions // 2 - 1, 223 for
Whisper), the limit OpenAI's decoder and transformers' long-form mode use. The prompt stays in
`Transcript.ids` so every scoring pass sees it, and `Transcript.keep` points only at transcript
tokens, so a prompt token is never scored.

Long-form decoding. `transcribe_long` runs transformers' long-form generate. With
`temperature_fallback=True` it goes through `decode_windows`, which runs the same generate with
Whisper's temperature fallback and records every window (see `decode_windows`). `beam_size` decodes
with beam search at temperature 0, as OpenAI's whisper and faster-whisper do. `transcript_from_ids`
and `span_features` replay one recorded window exactly (see ways.trace).
"""
from __future__ import annotations

import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch

from .base import SR, Backend, Transcript

FALLBACK_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
"""Whisper's temperature schedule: greedy first, then sampling at each higher temperature in turn."""
HOP = 160
"""Samples per log-mel frame (10 ms at 16 kHz)."""
CONTEXT = 3 * HOP
"""Samples on each side of a window that span_features reads, so that every frame the window's audio
touches is computed as it is in the whole file."""


class _Attentions:
    """The two fields of a generate output that transformers' token-timestamp helper reads."""

    def __init__(self, sequences, cross_attentions):
        self.sequences, self.cross_attentions = sequences, cross_attentions

    def __contains__(self, key):
        return False


@dataclass
class DecodedWindow:
    """One window of long-form decoding, as the decoder ran it.

    start_s and end_s are the audio the window covers in the file (Whisper's long-form seeking decides
    where the next window starts). prompt_ids is the decoder input before the first output token: the
    `<|startofprev|>` block with the earlier text when there is one, then the start tokens. output_ids is
    what the decoder wrote, without the end token, timestamp tokens included. kept is how many of the
    output tokens long-form decoding kept: the rest, after the last complete segment, are thrown away and
    decoded again in the next window. temperature, compression_ratio, avg_logprob and no_speech_prob
    belong to the attempt that was kept, attempts lists every attempt in order. skipped is True when the
    window was dropped as silence (no-speech probability above its threshold with a low log-probability).
    segments are the segments long-form decoding cut from the kept tokens (start_s, end_s in the file and
    their tokens). features, when asked for, is the [1, n_mels, 3000] input the encoder received."""
    start_s: float
    end_s: float
    prompt_ids: list[int]
    output_ids: list[int]
    temperature: float
    compression_ratio: float | None
    avg_logprob: float | None
    no_speech_prob: float | None
    kept: int
    skipped: bool = False
    attempts: list[dict] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)
    features: torch.Tensor | None = None


@dataclass
class LongForm:
    """The text of a long-form decode and its windows. settings holds the decoding options."""
    text: str
    windows: list[DecodedWindow]
    settings: dict


def _beams(beam_size: int | None) -> int:
    """The beam width of a decode: 1 (greedy) for None."""
    if beam_size is None:
        return 1
    if int(beam_size) != beam_size or beam_size < 1:
        raise ValueError(f"beam_size must be a whole number of at least 1, not {beam_size}")
    return int(beam_size)


def text_compression_ratio(text: str) -> float:
    """Bytes of the text over bytes of its zlib compression, as OpenAI's whisper and faster-whisper compute it."""
    b = text.encode("utf-8")
    return len(b) / len(zlib.compress(b))


def raw_log_mel(extractor, waves: np.ndarray) -> torch.Tensor:
    """log10 mel power of a batch of waveforms [B, N] on the CPU, before Whisper's normalisation: the steps
    of WhisperFeatureExtractor._torch_extract_fbank_features up to its clamp at the maximum minus 8.
    Returns [B, n_mels, N // 160]."""
    w = torch.from_numpy(np.ascontiguousarray(waves, np.float32))
    stft = torch.stft(w, extractor.n_fft, extractor.hop_length, window=torch.hann_window(extractor.n_fft), return_complex=True)
    mel = torch.from_numpy(extractor.mel_filters).to(torch.float32).T @ (stft[..., :-1].abs() ** 2)
    return torch.clamp(mel, min=1e-10).log10()


class FileFeatures:
    """The encoder input that transformers' long-form decoding gives the window [start_frame, end_frame) of
    a file, for that window's audio or any changed copy of it (an erased or silenced window).

    Long-form decoding computes the log-mel of the whole file once, clamps it at the file's maximum minus
    8 (log10 units), scales it, cuts the window's frames out and pads them with zeros to 3000 frames. A
    window's own audio computed alone differs at its edges, in that clamp and in the padding. This class
    puts the given samples into the file, recomputes only the frames they touch (with CONTEXT samples of
    the file on each side) and takes the maximum over the whole changed file, so the result is what the
    decoder would have received for a file holding that audio. tests/test_trace.py checks it against the
    features long-form decoding gave the encoder."""

    def __init__(self, extractor, wav: np.ndarray, start_frame: int, end_frame: int, n_frames: int = 3000):
        self.extractor, self.wav = extractor, np.asarray(wav, np.float32)
        raw = raw_log_mel(extractor, self.wav[None])[0]
        self.n_total = raw.shape[-1]
        if not 0 <= start_frame < end_frame <= self.n_total or end_frame - start_frame > n_frames:
            raise ValueError(f"frames {start_frame} to {end_frame} are not a window of this file, which has {self.n_total} frames")
        self.fa, self.fb, self.n_frames = int(start_frame), int(end_frame), int(n_frames)
        self.a, self.b = self.fa * HOP, min(self.fb * HOP, len(self.wav))
        lo, hi = max(self.fa - 1, 0), min(self.fb + 1, self.n_total - 1)
        outside = torch.cat([raw[:, :lo], raw[:, hi + 1:]], dim=1)
        self.max_outside = float(outside.max()) if outside.numel() else -np.inf
        self.a0, self.b1 = max(0, self.a - CONTEXT), min(len(self.wav), self.b + CONTEXT)
        self.lo, self.hi = lo - self.a0 // HOP, hi - self.a0 // HOP

    @property
    def n_samples(self) -> int:
        return self.b - self.a

    def __call__(self, wavs: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        wavs = np.asarray(wavs, np.float32)
        if wavs.ndim != 2 or wavs.shape[1] != self.n_samples:
            raise ValueError(f"this window holds {self.n_samples} samples, not {wavs.shape[-1]}")
        ext = np.repeat(self.wav[None, self.a0:self.b1], len(wavs), axis=0)
        ext[:, self.a - self.a0:self.b - self.a0] = wavs
        raw = raw_log_mel(self.extractor, ext)
        top = raw[:, :, self.lo:self.hi + 1].amax(dim=(1, 2)).clamp(min=self.max_outside)
        f0 = self.fa - self.a0 // HOP
        seg = raw[:, :, f0:f0 + self.fb - self.fa]
        seg = (torch.maximum(seg, (top - 8.0)[:, None, None]) + 4.0) / 4.0
        feats = torch.nn.functional.pad(seg, (0, self.n_frames - seg.shape[-1]))
        mask = torch.zeros(len(wavs), self.n_frames, dtype=torch.long)
        mask[:, :seg.shape[-1]] = 1
        return feats, mask


class WhisperBackend(Backend):
    name = "hf-whisper"
    supports_surprisal = True
    supports_prev_text = True
    _span_features = None

    def __init__(self, model_id: str = "openai/whisper-base", revision: str | None = None,
                 device: str | None = None, language: str = "en", fast_attention: bool = True):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.model_id, self.revision, self.language = model_id, revision, language
        self.fast_attention = fast_attention
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = WhisperProcessor.from_pretrained(model_id, revision=revision)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=torch.float32, attn_implementation="eager").to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.eot = self.proc.tokenizer.eos_token_id
        self.max_seconds = 30.0
        self.max_tokens = int(self.model.config.max_target_positions)
        self.prompt_limit = self.max_tokens // 2 - 1
        self.has_alignment_heads = getattr(self.model.generation_config, "alignment_heads", None) is not None

    @contextmanager
    def _attention(self, implementation: str):
        """Run the model with one attention implementation, then put the eager one back."""
        self.model.set_attn_implementation(implementation)
        try:
            yield
        finally:
            self.model.set_attn_implementation("eager")

    def describe(self) -> dict:
        return dict(super().describe(), scoring_attention="sdpa" if self.fast_attention else "eager")

    def features(self, wavs: np.ndarray):
        if self._span_features is not None:
            feats, am = self._span_features(np.asarray(wavs, np.float32))
            return feats.to(self.device), am.to(self.device)
        f = self.proc.feature_extractor(list(np.asarray(wavs, np.float32)), sampling_rate=SR, return_tensors="pt",
                                        return_attention_mask=True, device=self.device)
        return f.input_features.to(self.device), f.attention_mask.to(self.device)

    def start_tokens(self) -> list[int]:
        """The tokens generate forces after any prompt: start of transcript, language and task on a
        multilingual model, and no timestamps."""
        g = self.model.generation_config
        ids = [int(g.decoder_start_token_id)]
        if getattr(g, "is_multilingual", False):
            ids += [int(g.lang_to_id[f"<|{self.language}|>"]), int(g.task_to_id["transcribe"])]
        return ids + [int(g.no_timestamps_token_id)]

    def prompt_ids(self, prev_text: str | None) -> tuple[np.ndarray, str | None]:
        """`<|startofprev|>` and the earlier text's tokens, shortened from the front to `prompt_limit`
        text tokens. Returns the ids and the text they stand for (None when there is no earlier text)."""
        if prev_text is None or not prev_text.strip():
            return np.zeros(0, np.int64), None
        ids = np.asarray(self.proc.get_prompt_ids(prev_text, return_tensors="np"), np.int64).reshape(-1)
        text_ids = ids[1:][-self.prompt_limit:]
        used = self.proc.tokenizer.decode(text_ids.tolist()).strip()
        return np.concatenate([ids[:1], text_ids]), used

    def _sequence(self, prompt: np.ndarray, body: np.ndarray, prev_text: str | None, source: str, times=None) -> Transcript:
        """Transcript over prompt + body, where body starts at the start-of-transcript token. times, when
        given, holds one value per position of prompt + body."""
        seq = np.concatenate([prompt, body]).astype(np.int64)
        n_prompt = len(prompt)
        keep = np.array([i - 1 for i in range(n_prompt + 1, len(seq)) if seq[i] < self.eot], dtype=np.int64)
        tok = self.proc.tokenizer
        pieces = [tok.decode([int(seq[p + 1])]) for p in keep]
        text = tok.decode(seq[n_prompt:], skip_special_tokens=True).strip()
        tr = Transcript(ids=seq, keep=keep, pieces=pieces, text=text, times=times[keep + 1] if times is not None else None,
                        n_prompt=n_prompt, prev_text=prev_text, source=source)
        tr.group_words()
        return tr

    def transcribe(self, wav: np.ndarray, prev_text: str | None = None) -> Transcript:
        prompt, used = self.prompt_ids(prev_text)
        feats, am = self.features(np.asarray(wav, np.float32)[None])
        kw = dict(prompt_ids=torch.as_tensor(prompt, device=self.device)) if len(prompt) else {}
        with torch.no_grad():
            out = self.model.generate(feats, attention_mask=am, language=self.language, task="transcribe",
                                      return_token_timestamps=self.has_alignment_heads, return_dict_in_generate=True, **kw)
        seq = out["sequences"][0].cpu().numpy()
        times = out["token_timestamps"][0].float().cpu().numpy() if self.has_alignment_heads else None
        if len(prompt) and not np.array_equal(seq[:len(prompt)], prompt):
            raise RuntimeError("generate did not return the prompt in front of the transcript. This transformers version is not supported.")
        return self._sequence(prompt, seq[len(prompt):], used, "model", times=times)

    def transcribe_long(self, wav: np.ndarray, temperature_fallback: bool = False, seed: int | None = None,
                        beam_size: int | None = None) -> str:
        """Text of audio of any length, decoded as Whisper's long-form mode does: 30 s windows, each
        conditioned on the text decoded before it (condition_on_prev_tokens), greedy, with no
        temperature fallback. Audio of 30 s or less is one window.

        temperature_fallback=True decodes with Whisper's temperature fallback instead, through
        decode_windows (which also reports every window), and seed makes its sampling repeatable. beam_size
        above 1 decodes with beam search at temperature 0, also through decode_windows."""
        wav = np.asarray(wav, np.float32)
        if temperature_fallback or seed is not None or _beams(beam_size) > 1:
            return self.decode_windows(wav, temperature_fallback=temperature_fallback, seed=seed, beam_size=beam_size).text
        if len(wav) <= self.max_seconds * SR:
            return self.transcribe(wav).text
        f = self.proc.feature_extractor(wav, sampling_rate=SR, return_tensors="pt", truncation=False, padding="longest",
                                        return_attention_mask=True)
        with torch.no_grad():
            out = self.model.generate(f.input_features.to(self.device), attention_mask=f.attention_mask.to(self.device),
                                      language=self.language, task="transcribe", return_timestamps=True, condition_on_prev_tokens=True)
        seq = out["sequences"] if isinstance(out, dict) else out
        return self.proc.tokenizer.decode(seq[0], skip_special_tokens=True).strip()

    def long_form_features(self, wav: np.ndarray):
        """The log-mel features of a whole file and their mask, as transcribe_long computes them for generate."""
        return self.proc.feature_extractor(np.asarray(wav, np.float32), sampling_rate=SR, return_tensors="pt", truncation=False,
                                           padding="longest", return_attention_mask=True)

    def decode_windows(self, wav: np.ndarray, temperature_fallback: bool = False, seed: int | None = None,
                       temperatures: tuple[float, ...] = FALLBACK_TEMPERATURES, compression_ratio_threshold: float = 2.4,
                       logprob_threshold: float = -1.0, no_speech_threshold: float = 0.6, keep_features: bool = False,
                       beam_size: int | None = None) -> LongForm:
        """Long-form decoding of a whole file with a report of every window.

        The decoding is transformers' long-form generate (WhisperGenerationMixin.generate with timestamps
        and condition_on_prev_tokens), called with the features transcribe_long gives it. The report is
        read from inside that generate: WAYS wraps three of its steps on this model instance for the
        duration of the call (generate_with_fallback, _need_fallback and _retrieve_segment), records their
        inputs and results, and passes them through unchanged.

        temperature_fallback=False is greedy decoding, the same decode as transcribe_long on audio longer
        than 30 s. compression_ratio and avg_logprob are then reported for each window but decide nothing,
        and no_speech_prob is None. temperature_fallback=True follows Whisper's rule: a window is decoded at
        each temperature of `temperatures` in turn, and is decoded again at the next one while its
        compression ratio is above compression_ratio_threshold or its average log-probability is below
        logprob_threshold, unless its no-speech probability is above no_speech_threshold and its
        log-probability is below logprob_threshold, in which case the window is skipped as silence. When the
        last temperature fails too, its result is kept. After a window decoded at 0.5 or above, the next
        window gets no earlier text. seed, when given, seeds torch before decoding, so the same seed, audio
        and model give the same output.

        Reference matched: transformers' long-form generate, which runs the loop, the seeking, the earlier
        text (the last max_target_positions // 2 - 1 tokens, 223 for Whisper), the average log-probability
        (end token included) and the no-speech probability. One step is changed: the compression ratio is
        the one of OpenAI's whisper and faster-whisper, zlib over the text (text_compression_ratio), because
        Whisper's threshold of 2.4 is defined on it. transformers' own ratio is taken over the bytes of the
        token ids, not the text, so the same threshold means something else there. How it was checked:
        tests/test_trace.py and tests/test_long_form_models.py compare the text with transcribe_long,
        check each attempt's decision against its reported numbers and the rule above, check each
        window's prompt against the earlier windows' segments cut to 223 tokens, check that the kept
        tokens of all windows decode to generate's text and that each window starts where long-form
        seeking puts it, and decode twice with one seed.

        beam_size above 1 decodes every attempt at temperature 0 with beam search of that width, the rule of
        OpenAI's whisper and faster-whisper (whose default is 5). Attempts at a higher temperature sample one
        sequence: transformers' long-form generate has no best_of, so the sampled attempts are not the best
        of several as they are in faster-whisper. The average log-probability of a beam attempt is the
        beam's sequences_scores, its summed log-probability over its length, which is what transformers
        compares with logprob_threshold. With beam_size above 1, each attempt records the beam width it ran
        with (num_beams) and the settings hold beam_size; greedy decodes report what they did before.
        transformers sets the width to 1 when it starts sampling and does not set it back, so after the
        first window that falls back every later window would decode greedily. WAYS sets the width again
        at the start of each window, and tests/test_trace.py checks that every temperature-0 attempt of
        every window ran with beam_size beams. beam_size None or 1 is greedy decoding, unchanged.

        keep_features=True keeps each window's encoder input in DecodedWindow.features."""
        from transformers.models.whisper.generation_whisper import WhisperNoSpeechDetection, _get_attr_from_logit_processors

        wav = np.asarray(wav, np.float32)
        f = self.long_form_features(wav)
        n_total = int(f.input_features.shape[-1])
        tok, m = self.proc.tokenizer, self.model
        windows: list[DecodedWindow] = []
        frames = int(m.config.max_source_positions) * 2

        def text_of(tokens) -> str:
            return tok.decode([int(t) for t in tokens if int(t) < self.eot]).strip()

        def need_fallback(seek_sequence, seek_outputs, index, logits_processor, generation_config, vocab_size, temperature):
            needs, skip = orig_need(seek_sequence, seek_outputs, index, logits_processor, generation_config, vocab_size, temperature)
            out = seek_outputs[index]
            lp = None
            if isinstance(out, dict) and out.get("sequences_scores") is not None:
                lp = float(out["sequences_scores"])
            elif isinstance(out, dict) and out.get("scores") is not None:
                lp = float(m._retrieve_avg_logprobs(out["scores"], seek_sequence, temperature or 0.0))
            nsp = None
            if generation_config.no_speech_threshold is not None:
                nsp = float(_get_attr_from_logit_processors(logits_processor, WhisperNoSpeechDetection, "no_speech_prob")[index])
            windows[-1].attempts.append(dict(temperature=float(temperature or 0.0), compression_ratio=text_compression_ratio(text_of(seek_sequence)),
                                             avg_logprob=lp, no_speech_prob=nsp, fallback=bool(needs), skipped=bool(skip),
                                             output_ids=[int(t) for t in seek_sequence if int(t) != self.eot]))
            if beams > 1:
                windows[-1].attempts[-1]["num_beams"] = int(generation_config.num_beams or 1)
            return needs, skip

        def with_fallback(**kw):
            seek = int(kw["seek"][kw["batch_idx_map"][0]])
            windows.append(DecodedWindow(start_s=seek * HOP / SR, end_s=min(seek + frames, n_total) * HOP / SR,
                                         prompt_ids=[int(t) for t in kw["decoder_input_ids"][0]], output_ids=[], temperature=0.0,
                                         compression_ratio=None, avg_logprob=None, no_speech_prob=None, kept=0,
                                         features=kw["segment_input"][:1].detach().cpu().clone() if keep_features else None))
            if beams > 1:
                kw["generation_config"].num_beams = beams
            result = orig_fallback(**kw)
            w, last = windows[-1], windows[-1].attempts[-1]
            w.output_ids = [int(t) for t in result[0][0]]
            w.skipped = bool(result[2][0])
            w.temperature, w.compression_ratio, w.avg_logprob, w.no_speech_prob = (last[k] for k in ("temperature", "compression_ratio", "avg_logprob", "no_speech_prob"))
            for o in result[1]:
                if isinstance(o, dict):
                    o.pop("scores", None)
            return result

        def segment(**kw):
            segments, offset = orig_segment(**kw)
            windows[-1].kept = int(sum(len(s["tokens"]) for s in segments))
            windows[-1].segments = [dict(start_s=float(s["start"]), end_s=float(s["end"]), tokens=[int(t) for t in s["tokens"]]) for s in segments]
            return segments, offset

        orig_fallback, orig_need, orig_segment = m.generate_with_fallback, m._need_fallback, m._retrieve_segment
        kw = dict(language=self.language, task="transcribe", return_timestamps=True, condition_on_prev_tokens=True,
                  return_dict_in_generate=True, output_scores=True)
        beams = _beams(beam_size)
        if beams > 1:
            kw.update(num_beams=beams)
        settings = dict(temperature_fallback=bool(temperature_fallback), seed=seed)
        if beams > 1:
            settings.update(beam_size=beams)
        if temperature_fallback:
            kw.update(temperature=tuple(float(t) for t in temperatures), compression_ratio_threshold=float(compression_ratio_threshold),
                      logprob_threshold=float(logprob_threshold), no_speech_threshold=float(no_speech_threshold))
            settings.update(temperatures=list(kw["temperature"]), compression_ratio_threshold=kw["compression_ratio_threshold"],
                            logprob_threshold=kw["logprob_threshold"], no_speech_threshold=kw["no_speech_threshold"])
        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        m.generate_with_fallback, m._need_fallback, m._retrieve_segment = with_fallback, need_fallback, segment
        if temperature_fallback:
            m._retrieve_compression_ratio = lambda tokens, vocab_size: text_compression_ratio(text_of(tokens))
        try:
            with torch.no_grad():
                out = m.generate(f.input_features.to(self.device), attention_mask=f.attention_mask.to(self.device), **kw)
        finally:
            for name in ("generate_with_fallback", "_need_fallback", "_retrieve_segment", "_retrieve_compression_ratio"):
                m.__dict__.pop(name, None)
        seq = out["sequences"] if isinstance(out, dict) else out
        return LongForm(text=tok.decode(seq[0], skip_special_tokens=True).strip(), windows=windows, settings=settings)

    @contextmanager
    def span_features(self, fn):
        """Within the block, features() turns waveforms into encoder input with fn (for instance a FileFeatures),
        so every scoring pass, erased clips and digital silence included, sees a window as the decoder did."""
        old = self._span_features
        self._span_features = fn
        try:
            yield
        finally:
            self._span_features = old

    def special_ids(self) -> dict:
        """The special tokens a decoding trace can hold, for checking one against this model."""
        g = self.model.generation_config
        out = dict(sot=int(g.decoder_start_token_id), prev=int(getattr(g, "prev_sot_token_id", None) or self.proc.tokenizer.convert_tokens_to_ids("<|startofprev|>")),
                   no_timestamps=int(g.no_timestamps_token_id), timestamp_begin=int(g.no_timestamps_token_id) + 1,
                   vocab=int(self.model.config.vocab_size), eot=int(self.eot))
        out["tasks"] = sorted(int(v) for v in (getattr(g, "task_to_id", None) or {}).values())
        out["languages"] = sorted(int(v) for v in (getattr(g, "lang_to_id", None) or {}).values())
        return out

    def transcript_from_ids(self, prompt_ids, output_ids, wav: np.ndarray | None = None) -> Transcript:
        """A Transcript over exactly these decoder tokens: prompt_ids is everything the decoder read before
        its first output token (an optional `<|startofprev|>` block, then `<|startoftranscript|>` and the
        start tokens), output_ids what it wrote. The decoder input of every scoring pass is prompt_ids
        followed by output_ids, and only the text tokens of output_ids are scored: timestamp tokens and the
        end token stay in the sequence, as the decoder saw them, but are not scored. Nothing is tokenised
        again. With `wav`, token timestamps come from one teacher-forced pass, as in transcript_from_text."""
        sp = self.special_ids()
        prompt = np.asarray(prompt_ids, np.int64).reshape(-1)
        out = np.asarray(output_ids, np.int64).reshape(-1)
        seq = np.concatenate([prompt, out])
        if len(seq) and (seq.min() < 0 or seq.max() >= sp["vocab"]):
            raise ValueError(f"the trace holds token ids outside {self.model_id}'s vocabulary of {sp['vocab']}")
        sot = np.flatnonzero(prompt == sp["sot"])
        if not len(sot):
            raise ValueError("the prompt ids hold no <|startoftranscript|> token, so they are not a Whisper decoder prompt for this model")
        n_prompt = int(sot[0])
        if n_prompt and prompt[0] != sp["prev"]:
            raise ValueError("the prompt ids hold tokens before <|startoftranscript|> that do not start with <|startofprev|>")
        start = prompt[n_prompt + 1:]
        if (start < self.eot).any():
            raise ValueError("the prompt ids hold text tokens after <|startoftranscript|>. Put earlier text in the <|startofprev|> block "
                             "and the transcript in the output ids.")
        if sp["tasks"] and len(start) and not set(start.tolist()) & set(sp["tasks"]):
            raise ValueError(f"the start tokens {start.tolist()} hold no task token of {self.model_id}. Was the trace made with a model "
                             "that numbers its special tokens differently?")
        if (out[:-1] == self.eot).any():
            raise ValueError("the output ids hold <|endoftext|> before their end")
        if len(seq) > self.max_tokens:
            raise ValueError(f"{self.model_id} reads at most {self.max_tokens} decoder tokens and this window holds {len(seq)}")
        n_in = len(prompt)
        keep = np.array([i - 1 for i in range(n_in, len(seq)) if seq[i] < self.eot], dtype=np.int64)
        if not len(keep):
            raise ValueError("the output ids hold no text token to score")
        tok = self.proc.tokenizer
        prev = tok.decode(prompt[1:n_prompt].tolist(), skip_special_tokens=True).strip() if n_prompt else None
        times = None
        if wav is not None and self.has_alignment_heads:
            times = self._teacher_forced_times(seq, n_in, wav)[keep + 1]
        tr = Transcript(ids=seq, keep=keep, pieces=[tok.decode([int(seq[p + 1])]) for p in keep],
                        text=tok.decode(out.tolist(), skip_special_tokens=True).strip(), times=times, n_prompt=n_prompt,
                        prev_text=prev or None, source="trace")
        tr.group_words()
        return tr

    def transcript_from_text(self, text: str, prev_text: str | None = None, wav: np.ndarray | None = None) -> Transcript:
        """Tokenize `text` with Whisper's tokenizer behind the same start tokens generate uses. With
        `wav`, token timestamps come from one teacher-forced pass and the same cross-attention
        alignment transformers applies when it generates."""
        if not text or not text.strip():
            raise ValueError("the given transcript is empty")
        tok = self.proc.tokenizer
        body_ids = np.asarray(tok.encode(" " + text.strip(), add_special_tokens=False), np.int64)
        if (body_ids >= self.eot).any():
            bad = tok.convert_ids_to_tokens(int(body_ids[body_ids >= self.eot][0]))
            raise ValueError(f"the given transcript contains the special token {bad}, which a transcript cannot hold")
        prompt, used = self.prompt_ids(prev_text)
        body = np.concatenate([self.start_tokens(), body_ids, [self.eot]]).astype(np.int64)
        n = len(prompt) + len(body)
        if n > self.max_tokens:
            raise ValueError(f"{self.model_id} reads at most {self.max_tokens} decoder tokens. The earlier text takes {len(prompt)} and the "
                             f"transcript {len(body)}. Give a shorter transcript or a shorter stretch of audio.")
        times = None
        if wav is not None and self.has_alignment_heads:
            times = self._teacher_forced_times(np.concatenate([prompt, body]), len(prompt) + len(self.start_tokens()), wav)
        return self._sequence(prompt, body, used, "given", times=times)

    def _teacher_forced_times(self, seq: np.ndarray, n_input: int, wav: np.ndarray) -> np.ndarray:
        """Seconds per position of seq, from the cross-attention of one eager pass over seq[:-1].

        generate collects one cross-attention row per decoder input, which is the same set of rows this
        pass computes at once, so transformers' alignment helper can read them unchanged. The first
        `n_input` positions (prompt and start tokens) get 0.0, as in generate."""
        feats, am = self.features(np.asarray(wav, np.float32)[None])
        ids = torch.as_tensor(seq, device=self.device)[None]
        with torch.no_grad():
            out = self.model(input_features=feats, decoder_input_ids=ids[:, :-1], output_attentions=True)
        fake = _Attentions(ids, (tuple(out.cross_attentions),))
        ts = self.model._extract_token_timestamps(fake, self.model.generation_config.alignment_heads,
                                                  num_frames=int(am.sum()), num_input_ids=n_input)
        return ts[0].float().cpu().numpy()

    def surprisal(self, wavs: np.ndarray, tr: Transcript):
        feats, _ = self.features(np.asarray(wavs, np.float32))
        seq = torch.as_tensor(tr.ids, device=self.device)
        keep = torch.as_tensor(tr.keep, device=self.device)
        dec_in = seq[:-1].unsqueeze(0).expand(feats.shape[0], -1)
        with torch.no_grad(), self._attention("sdpa" if self.fast_attention else "eager"):
            logits = self.model(input_features=feats, decoder_input_ids=dec_in).logits.float()
        lp = torch.log_softmax(logits, -1)
        tgt = seq[1:]
        pos = torch.arange(len(tgt), device=self.device)
        s = -lp[:, pos, tgt][:, keep]
        arg = logits[:, keep].argmax(-1)
        return s.cpu().numpy(), arg.cpu().numpy()

    def encode(self, wav: np.ndarray | None = None, features: torch.Tensor | None = None):
        """Encoder states of one clip, from its waveform or from ready log-mel features [1, n_mels, 3000]
        (for instance a window of Whisper's long-form mode, as the model received it)."""
        if features is None:
            features, _ = self.features(np.asarray(wav, np.float32)[None])
        with torch.no_grad(), self._attention("sdpa" if self.fast_attention else "eager"):
            return self.model.get_encoder()(input_features=features.to(self.device)).last_hidden_state

    def score_sequences(self, enc, seqs: list[np.ndarray], positions: list[np.ndarray], batch: int = 8) -> list[np.ndarray]:
        """Teacher-forced surprisal at chosen positions of several decoder sequences over one clip's
        encoder states (from encode). positions[i] holds indices p into seqs[i][1:], and the value is
        -log p(seqs[i][p + 1] | seqs[i][:p + 1], audio) over the full vocabulary, as surprisal() computes it.
        Sequences of similar length run together, `batch` at a time, padded on the right (a causal decoder
        never reads the padding)."""
        out: list[np.ndarray | None] = [None] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for c in range(0, len(order), batch):
            idx = order[c:c + batch]
            ids = torch.full((len(idx), max(len(seqs[i]) for i in idx) - 1), self.eot, dtype=torch.long, device=self.device)
            for r, i in enumerate(idx):
                ids[r, :len(seqs[i]) - 1] = torch.as_tensor(np.asarray(seqs[i][:-1], np.int64), device=self.device)
            with torch.no_grad(), self._attention("sdpa" if self.fast_attention else "eager"):
                logits = self.model(encoder_outputs=(enc.expand(len(idx), -1, -1),), decoder_input_ids=ids, use_cache=False).logits
            for r, i in enumerate(idx):
                out[i] = _gather(logits[r], seqs[i], positions[i])
        return out


def _gather(logits, seq, positions) -> np.ndarray:
    """-log softmax(logits[p])[seq[p + 1]] for each p in positions, in float32."""
    p = np.asarray(positions, np.int64)
    if not len(p):
        return np.zeros(0, np.float32)
    lp = torch.log_softmax(logits[torch.as_tensor(p, device=logits.device)].float(), -1)
    tgt = torch.as_tensor(np.asarray(seq, np.int64)[p + 1], device=logits.device)
    return (-lp[torch.arange(len(p), device=logits.device), tgt]).cpu().numpy()
