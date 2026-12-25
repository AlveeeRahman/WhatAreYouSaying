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
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from .base import SR, Backend, Transcript


class _Attentions:
    """The two fields of a generate output that transformers' token-timestamp helper reads."""

    def __init__(self, sequences, cross_attentions):
        self.sequences, self.cross_attentions = sequences, cross_attentions

    def __contains__(self, key):
        return False


class WhisperBackend(Backend):
    name = "hf-whisper"
    supports_surprisal = True
    supports_prev_text = True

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

    def transcribe_long(self, wav: np.ndarray) -> str:
        """Text of audio of any length, decoded as Whisper's long-form mode does: 30 s windows, each
        conditioned on the text decoded before it (condition_on_prev_tokens), greedy, with no
        temperature fallback. Audio of 30 s or less is one window."""
        wav = np.asarray(wav, np.float32)
        if len(wav) <= self.max_seconds * SR:
            return self.transcribe(wav).text
        f = self.proc.feature_extractor(wav, sampling_rate=SR, return_tensors="pt", truncation=False, padding="longest",
                                        return_attention_mask=True)
        with torch.no_grad():
            out = self.model.generate(f.input_features.to(self.device), attention_mask=f.attention_mask.to(self.device),
                                      language=self.language, task="transcribe", return_timestamps=True, condition_on_prev_tokens=True)
        seq = out["sequences"] if isinstance(out, dict) else out
        return self.proc.tokenizer.decode(seq[0], skip_special_tokens=True).strip()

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
