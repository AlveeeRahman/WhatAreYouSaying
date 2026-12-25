"""Earlier text, given transcripts and stretches of a long file, on CPU with no downloaded weights.

The Whisper checks run a tiny randomly initialised WhisperForConditionalGeneration built from a config,
so the scoring code is the real one and only the weights are made up."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ways import explain
from ways.attribution import Attribution, cut
from ways.backends.base import Backend, Transcript
from ways.metrics import clip_summary, token_summary

EOT, SOT_PREV = 50257, 50361
START = [50258, 50259, 50359, 50363]


class _Tok:
    """The few tokenizer calls the backend makes, over made-up ids below the end token."""

    def decode(self, ids, skip_special_tokens=False):
        return "".join(f" t{int(i)}" for i in ids if not skip_special_tokens or int(i) < EOT)

    def encode(self, text, add_special_tokens=False):
        return [100 + len(w) for w in text.split()]


def _tiny_whisper():
    from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration

    from ways.backends.hf_whisper import WhisperBackend

    torch.manual_seed(0)
    cfg = WhisperConfig(vocab_size=51865, d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                        decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16, max_target_positions=448)
    be = WhisperBackend.__new__(WhisperBackend)
    be.model = WhisperForConditionalGeneration(cfg).eval()
    be.model_id, be.device, be.fast_attention, be.eot = "tiny-random", "cpu", True, EOT
    be.max_tokens, be.prompt_limit, be.has_alignment_heads, be.max_seconds = 448, 223, False, 30.0
    tok = _Tok()
    be.proc = SimpleNamespace(feature_extractor=WhisperFeatureExtractor(), tokenizer=tok,
                              get_prompt_ids=lambda text, return_tensors="np": np.array([SOT_PREV] + tok.encode(text)))
    be.start_tokens = lambda: list(START)
    return be


def test_scored_positions_never_include_prompt_tokens():
    be = _tiny_whisper()
    wav = (0.1 * np.sin(np.arange(16000) / 7)).astype(np.float32)
    prompt = np.array([SOT_PREV, 11, 12, 13])
    tr = be._sequence(prompt, np.array(START + [21, 22, 23, EOT]), "earlier", "given")
    assert tr.n_prompt == 4 and tr.token_ids().tolist() == [21, 22, 23]
    assert all(p + 1 >= tr.n_prompt + len(START) for p in tr.keep)
    S, arg = be.surprisal(wav[None], tr)
    assert S.shape == arg.shape == (1, 3)
    feats, _ = be.features(wav[None])
    ids = torch.as_tensor(tr.ids)
    with torch.no_grad():
        lp = torch.log_softmax(be.model(input_features=feats, decoder_input_ids=ids[None, :-1]).logits[0].float(), -1)
    by_hand = [-float(lp[p, ids[p + 1]]) for p in tr.keep]
    assert np.allclose(S[0], by_hand, atol=1e-5)


def test_the_prompt_changes_the_scores_but_not_what_is_scored():
    be = _tiny_whisper()
    wav = np.zeros(16000, np.float32)
    body = np.array(START + [21, 22, 23, EOT])
    plain = be._sequence(np.zeros(0, np.int64), body, None, "given")
    a = be._sequence(np.array([SOT_PREV, 11, 12]), body, "a", "given")
    b = be._sequence(np.array([SOT_PREV, 31, 32, 33, 34]), body, "b", "given")
    scores = [be.surprisal(wav[None], t)[0][0] for t in (plain, a, b)]
    assert [t.token_ids().tolist() for t in (plain, a, b)] == [[21, 22, 23]] * 3
    assert not np.allclose(scores[0], scores[1]) and not np.allclose(scores[1], scores[2])


def test_earlier_text_is_cut_to_the_decoder_limit_from_the_front():
    be = _tiny_whisper()
    words = " ".join("w" * (1 + k % 9) for k in range(400))
    ids, used = be.prompt_ids(words)
    full = be.proc.get_prompt_ids(words)
    assert len(ids) == 1 + 223 and ids[0] == SOT_PREV and ids[1:].tolist() == full[1:][-223:].tolist()
    assert be.prompt_ids("  ")[1] is None and len(be.prompt_ids(None)[0]) == 0


def test_given_transcript_is_built_behind_the_start_tokens_and_checked():
    be = _tiny_whisper()
    tr = be.transcript_from_text("one three", prev_text="before this")
    assert tr.source == "given" and tr.prev_text is not None and tr.ids[tr.n_prompt:tr.n_prompt + 4].tolist() == START
    assert tr.token_ids().tolist() == [103, 105] and tr.ids[-1] == EOT
    with pytest.raises(ValueError, match="decoder tokens"):
        be.transcript_from_text(" ".join(["x"] * 300), prev_text=" ".join(["y"] * 300))
    be.proc.tokenizer.encode = lambda text, add_special_tokens=False: [100, EOT + 5]
    be.proc.tokenizer.convert_ids_to_tokens = lambda i: "<|en|>"
    with pytest.raises(ValueError, match="special token"):
        be.transcript_from_text("hello")
    with pytest.raises(ValueError, match="empty"):
        be.transcript_from_text("   ")


class FakeBackend(Backend):
    """A white-box backend with earlier text: surprisal falls when patch 0 is present, timestamps 0.1 s apart."""
    name = "fake"
    model_id = "fake-model"
    supports_surprisal = True
    supports_prev_text = True
    device = "cpu"
    max_seconds = 30.0
    seen = {}

    def __init__(self, *a, **kw):
        FakeBackend.seen = dict(kw)

    def _tr(self, words, prev_text, source):
        K = len(words)
        return Transcript(ids=np.arange(K + 2), keep=np.arange(K), pieces=[" " + w for w in words], text=" ".join(words),
                          times=np.arange(K) * 0.1, n_prompt=0, prev_text=prev_text, source=source)

    def transcribe(self, wav, prev_text=None):
        return self._tr(["model", "words"], prev_text, "model")

    def transcript_from_text(self, text, prev_text=None, wav=None):
        return self._tr(text.split(), prev_text, "given")

    def transcribe_long(self, wav):
        return f"heard {len(wav) / 16000:g} seconds"

    def surprisal(self, wavs, tr):
        e = np.array([float(np.abs(w[:1600]).sum()) for w in wavs])
        S = np.repeat((1.0 / (1.0 + e))[:, None], tr.n_tokens, 1)
        return S, np.zeros_like(S, dtype=int)


def _wav(seconds=4.0):
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_explain_scores_a_given_transcript_with_earlier_text_on_a_stretch():
    att = explain(FakeBackend(), _wav(), patch_s=0.5, n_bands=2, batch=8, transcript="a b c", prev_text="before", start=1.0, end=2.5)
    assert att.transcript_source == "given" and att.prev_text == "before" and att.pieces == [" a", " b", " c"]
    assert att.offset_s == 1.0 and abs(att.duration - 1.5) < 1e-9 and att.delta.shape == (3, 2, 3)
    assert np.allclose(att.times, [1.0, 1.1, 1.2]) and att.words[0]["t0"] == 1.0


def test_a_ready_transcript_without_that_earlier_text_is_refused():
    be = FakeBackend()
    tr = be.transcribe(_wav())
    with pytest.raises(ValueError, match="holds no earlier text"):
        explain(be, _wav(), patch_s=0.5, n_bands=2, transcript=tr, prev_text="something else")
    tr.n_prompt, tr.prev_text = 3, "said before, shortened"
    assert explain(be, _wav(), patch_s=0.5, n_bands=2, transcript=tr, prev_text="said before").prev_text == "said before, shortened"


def test_cut_checks_the_stretch():
    piece, off = cut(_wav(4.0), 1.0, 3.0)
    assert len(piece) == 32000 and off == 1.0
    assert cut(_wav(4.0))[1] == 0.0
    for a, b in ((3.0, 1.0), (-1.0, 2.0), (1.0, 9.0)):
        with pytest.raises(ValueError, match="does not lie inside"):
            cut(_wav(4.0), a, b)


def test_black_box_backend_refuses_given_transcripts_and_earlier_text():
    from ways.backends.openai_compat import OpenAICompatBackend

    be = OpenAICompatBackend(base_url="http://127.0.0.1:9/v1")
    with pytest.raises(ValueError, match="cannot score a transcript"):
        explain(be, _wav(1.0), transcript="hello there")
    with pytest.raises(ValueError, match="no input for earlier text"):
        explain(be, _wav(1.0), prev_text="before")


def test_the_original_path_saves_no_new_field_and_a_stretch_keeps_them(tmp_path):
    added = ("offset_s", "prev_text", "n_prompt_tokens", "transcript_source", "stretch")
    att = explain(FakeBackend(), _wav(1.0), patch_s=0.5, n_bands=2)
    att.save(tmp_path / "a.npz")
    meta = json.loads(str(np.load(tmp_path / "a.npz", allow_pickle=False)["meta"]))
    assert not set(added) & set(meta)
    old = Attribution.load(tmp_path / "a.npz")
    assert old.offset_s == 0.0 and old.transcript_source == "model" and old.prev_text is None and old.stretch is False
    assert not set(added) & set(clip_summary(att, token_summary(att)))
    part = explain(FakeBackend(), _wav(2.0), patch_s=0.5, n_bands=2, start=0.5, end=1.5)
    part.save(tmp_path / "b.npz")
    meta = json.loads(str(np.load(tmp_path / "b.npz", allow_pickle=False)["meta"]))
    assert meta["offset_s"] == 0.5 and meta["stretch"] is True and Attribution.load(tmp_path / "b.npz").offset_s == 0.5
    assert clip_summary(part, token_summary(part))["start_s"] == 0.5


def _run_cli(monkeypatch, tmp_path, *args, seconds=4.0):
    import soundfile as sf

    import ways
    from ways.cli import main

    clip = tmp_path / "clip.wav"
    sf.write(clip, _wav(seconds), 16000)
    monkeypatch.setattr(ways, "load_backend", lambda kind, model=None, **kw: FakeBackend(kind=kind, model=model, **kw))
    main(["explain", str(clip), "--out", str(tmp_path / "out"), "--patch", "0.5", "--bands", "2", *args])
    return tmp_path / "out"


def test_cli_scores_a_transcript_from_a_file_with_earlier_text(monkeypatch, tmp_path, capsys):
    (tmp_path / "t.txt").write_text("given words here\n", encoding="utf-8")
    out = _run_cli(monkeypatch, tmp_path, "--transcript-file", str(tmp_path / "t.txt"), "--prev-text", "said before")
    summary = json.loads((out / "clip.json").read_text())["summary"]
    assert summary["transcript_source"] == "given" and summary["prev_text"] == "said before" and summary["n_units"] == 3
    printed = capsys.readouterr().out
    assert "given transcript: given words here" in printed and "earlier text: said before" in printed


def test_cli_stretch_reports_times_in_the_file(monkeypatch, tmp_path):
    out = _run_cli(monkeypatch, tmp_path, "--start", "1", "--end", "3")
    data = json.loads((out / "clip_1-3s.json").read_text())
    assert data["summary"]["start_s"] == 1.0 and data["summary"]["end_s"] == 3.0
    assert all(1.0 <= r["top_centre_s"] <= 3.0 and r["t_tok"] >= 1.0 for r in data["tokens"])


def test_cli_start_alone_takes_the_model_window_up_to_the_end_of_the_file(monkeypatch, tmp_path):
    out = _run_cli(monkeypatch, tmp_path, "--start", "30", seconds=70.0)
    assert json.loads((out / "clip_30-60s.json").read_text())["summary"]["end_s"] == 60.0
    out = _run_cli(monkeypatch, tmp_path, "--start", "50", seconds=70.0)
    assert json.loads((out / "clip_50-70s.json").read_text())["summary"]["end_s"] == 70.0


def test_cli_takes_earlier_text_from_the_audio_before_the_stretch(monkeypatch, tmp_path):
    out = _run_cli(monkeypatch, tmp_path, "--start", "2", "--end", "4", "--prev-text-auto")
    assert json.loads((out / "clip_2-4s.json").read_text())["summary"]["prev_text"] == "heard 2 seconds"
    with pytest.raises(SystemExit, match="no audio before it"):
        _run_cli(monkeypatch, tmp_path, "--prev-text-auto")


def test_cli_refuses_two_sources_for_the_same_text(monkeypatch, tmp_path):
    (tmp_path / "p.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="not both"):
        _run_cli(monkeypatch, tmp_path, "--transcript", "a", "--transcript-file", str(tmp_path / "p.txt"))
    with pytest.raises(SystemExit, match="not two of them"):
        _run_cli(monkeypatch, tmp_path, "--prev-text", "a", "--prev-text-auto", "--start", "1")


def test_cli_reports_a_clip_over_the_window_as_before_and_a_bad_stretch_with_a_message(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match=r"this clip is 31.0 s. Cut it into shorter clips first.$"):
        _run_cli(monkeypatch, tmp_path, seconds=31.0)
    with pytest.raises(SystemExit, match="Give a shorter stretch"):
        _run_cli(monkeypatch, tmp_path, "--start", "0", "--end", "31", seconds=31.0)
    with pytest.raises(SystemExit, match="does not lie inside"):
        _run_cli(monkeypatch, tmp_path, "--start", "2", "--end", "9")


def test_light_preset_and_a_given_flag_wins(monkeypatch, tmp_path):
    import soundfile as sf

    import ways
    from ways.cli import main

    clip = tmp_path / "clip.wav"
    sf.write(clip, _wav(2.0), 16000)
    monkeypatch.setattr(ways, "load_backend", lambda kind, model=None, **kw: FakeBackend(kind=kind, model=model, **kw))
    main(["explain", str(clip), "--light", "--out", str(tmp_path / "a")])
    s = json.loads((tmp_path / "a/clip.json").read_text())["summary"]
    assert FakeBackend.seen == dict(kind="hf-whisper", model="openai/whisper-tiny", device="cpu") and s["n_patches"] == 4 * 10
    main(["explain", str(clip), "--light", "--patch", "0.5", "--model", "openai/whisper-base", "--out", str(tmp_path / "b")])
    s = json.loads((tmp_path / "b/clip.json").read_text())["summary"]
    assert FakeBackend.seen["model"] == "openai/whisper-base" and s["n_patches"] == 4 * 4


def _crowded():
    """40 word labels on 4 bands, three to a patch: too many to separate on the 10 in figure."""
    delta = np.zeros((40, 4, 40), np.float32)
    for k in range(40):
        delta[k, k % 4, 2 + k // 3] = 1.0
    return SimpleNamespace(delta=delta, pieces=[f" word{k}" for k in range(40)], model="m", patch_s=0.2, n_bands=4, offset_s=0.0)


def test_a_crowded_light_figure_grows_wider_and_the_default_figure_does_not(monkeypatch, tmp_path):
    import soundfile as sf

    import ways
    import ways.plots
    from ways.cli import LIGHT_FIGURE_WIDTHS, main
    from ways.figure import LayoutError
    from ways.plots import clip_figure

    wav = (0.1 * np.random.default_rng(0).standard_normal(16000 * 8)).astype(np.float32)
    with pytest.raises(LayoutError):
        clip_figure(_crowded(), None, wav, tmp_path / "default.png")
    assert not (tmp_path / "default.png").exists()
    clip_figure(_crowded(), None, wav, tmp_path / "light.png", widths=LIGHT_FIGURE_WIDTHS)
    assert (tmp_path / "light.png").exists() and (tmp_path / "light.svg").exists()
    seen = []
    monkeypatch.setattr(ways.plots, "clip_figure", lambda *a, **kw: seen.append(kw))
    monkeypatch.setattr(ways, "load_backend", lambda kind, model=None, **kw: FakeBackend(kind=kind, model=model, **kw))
    clip = tmp_path / "clip.wav"
    sf.write(clip, _wav(2.0), 16000)
    main(["explain", str(clip), "--figure", "--out", str(tmp_path / "a")])
    main(["explain", str(clip), "--light", "--figure", "--out", str(tmp_path / "b")])
    assert "widths" not in seen[0] and seen[1]["widths"] == LIGHT_FIGURE_WIDTHS


def test_figure_labels_time_in_the_file_for_a_stretch(tmp_path):
    import matplotlib.pyplot as plt

    from ways.figure import ways_figure

    wav = _wav(3.0)
    model = dict(name="m", tokens=[" a", " b"], top=[(0, 2), (3, 20)], patch_s=0.1, n_bands=8)
    fig = ways_figure(wav, models=[model], out=tmp_path / "f.png", time_offset=120.0)
    labels = [t.get_text() for ax in fig.axes for t in ax.get_xticklabels() if t.get_text()]
    assert labels and all(120 <= float(s) <= 123 for s in labels) and fig.ways_overlaps == []
    plt.close(fig)
