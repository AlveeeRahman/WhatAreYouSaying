"""Word sources (ways.sources): each source is checked against a forward pass written out by hand on a
tiny randomly initialised Whisper, so the scoring code is the real one and only the weights are made up."""
import json

import numpy as np
import pytest
import torch
from test_prompt_and_given import EOT, SOT_PREV, START, FakeBackend, _tiny_whisper, _wav

from ways import explain
from ways.attribution import Attribution
from ways.backends.base import Backend, Transcript
from ways.sources import context_length, without_prompt_token, word_alone, word_sources

PROMPT = np.array([SOT_PREV, 11, 12, 13])
BODY = np.array(START + [21, 22, 23, 24, EOT])


def _by_hand(be, wav, seq, positions):
    feats, _ = be.features(wav[None])
    ids = torch.as_tensor(np.asarray(seq))
    with torch.no_grad():
        lp = torch.log_softmax(be.model(input_features=feats, decoder_input_ids=ids[None, :-1]).logits[0].float(), -1)
    return np.array([-float(lp[p, ids[p + 1]]) for p in positions])


def _clip():
    return (0.1 * np.sin(np.arange(16000) / 7)).astype(np.float32)


def _transcript(be, prompt=PROMPT, pieces=None):
    tr = be._sequence(prompt, BODY, "earlier" if len(prompt) else None, "given")
    if pieces is not None:
        tr.pieces = pieces
    return tr


def test_score_sequences_is_the_same_scoring_as_surprisal():
    be, wav = _tiny_whisper(), _clip()
    tr = _transcript(be)
    S, _ = be.surprisal(wav[None], tr)
    short = word_alone(tr, [2])
    got = be.score_sequences(be.encode(wav), [tr.ids, short[0]], [tr.keep, short[1]], batch=2)
    assert np.allclose(got[0], S[0], atol=1e-5)
    assert np.allclose(got[1], _by_hand(be, wav, *short), atol=1e-5)


def test_the_word_alone_keeps_the_context_and_its_own_pieces():
    be = _tiny_whisper()
    tr = _transcript(be, pieces=[" a", " b", "c", " d"])
    words = tr.group_words()
    assert [w["toks"] for w in words] == [[0], [1, 2], [3]]
    c = context_length(tr)
    assert c == len(PROMPT) + len(START)
    seq, pos = word_alone(tr, [1, 2])
    assert seq.tolist() == PROMPT.tolist() + START + [22, 23] and seq[pos + 1].tolist() == [22, 23]
    first, pos0 = word_alone(tr, [0])
    assert first.tolist() == tr.ids[:c + 1].tolist() and pos0.tolist() == [tr.keep[0]]


def test_each_source_matches_a_pass_written_out_by_hand():
    be, wav = _tiny_whisper(), _clip()
    tr = _transcript(be, pieces=[" a", " b", "c", " d"])
    ws = word_sources(be, tr, wav=wav, batch=3)
    ref = _by_hand(be, wav, tr.ids, tr.keep)
    silent = _by_hand(be, np.zeros_like(wav), tr.ids, tr.keep)
    plain = be._sequence(np.zeros(0, np.int64), BODY, None, "given")
    no_prompt = _by_hand(be, wav, plain.ids, plain.keep)
    for w in ws.words:
        t = w["toks"]
        assert w["surprisal"] == pytest.approx(ref[t].sum(), abs=1e-4)
        assert w["d_audio"] == pytest.approx((silent[t] - ref[t]).sum(), abs=1e-4)
        assert w["d_prev_text"] == pytest.approx((no_prompt[t] - ref[t]).sum(), abs=1e-4)
        alone = _by_hand(be, wav, *word_alone(tr, t))
        assert w["d_own_text"] == pytest.approx(alone.sum() - ref[t].sum(), abs=1e-4)
    assert ws.words[0]["d_own_text"] == pytest.approx(0.0, abs=1e-4)
    assert any(abs(w["d_own_text"]) > 1e-3 for w in ws.words[1:])
    assert ws.n_encoder == 2 and ws.n_decoder == 2 + 3 + 1


def test_without_earlier_text_there_is_no_prompt_source_and_no_map():
    be, wav = _tiny_whisper(), _clip()
    tr = _transcript(be, prompt=np.zeros(0, np.int64))
    ws = word_sources(be, tr, wav=wav)
    assert all(w["d_prev_text"] is None for w in ws.words) and ws.n_decoder == 1 + 4 + 1
    with pytest.raises(ValueError, match="needs earlier text"):
        word_sources(be, tr, wav=wav, prev_text_map=True)


def test_the_map_deletes_one_earlier_text_token_at_a_time():
    be, wav = _tiny_whisper(), _clip()
    tr = _transcript(be)
    ws = word_sources(be, tr, wav=wav, prev_text_map=True)
    assert ws.prev_text_map.shape == (4, len(PROMPT) - 1) and len(ws.prev_text_pieces) == len(PROMPT) - 1
    ref = _by_hand(be, wav, tr.ids, tr.keep)
    for j in range(1, len(PROMPT)):
        seq, keep = without_prompt_token(tr, j)
        assert seq.tolist() == np.delete(tr.ids, j).tolist() and SOT_PREV == seq[0]
        gone = _by_hand(be, wav, seq, keep)
        for wi, w in enumerate(ws.words):
            assert ws.prev_text_map[wi, j - 1] == pytest.approx((gone[w["toks"]] - ref[w["toks"]]).sum(), abs=1e-4)
    with pytest.raises(ValueError, match="not an earlier-text token"):
        without_prompt_token(tr, 0)


class _TextOnly(Backend):
    name = "text-only"
    model_id = "server"
    supports_surprisal = False
    max_seconds = 30.0

    def transcribe(self, wav, prev_text=None):
        tr = Transcript(ids=np.array([0, 1, 2]), keep=np.array([0, 1]), pieces=[" a", " b"], text="a b")
        tr.group_words()
        return tr


def test_explain_runs_the_mode_only_when_asked_and_refuses_what_it_cannot_do():
    be = _tiny_whisper()
    plain = explain(be, _clip(), patch_s=0.5, n_bands=2, transcript="one two", prev_text="before")
    assert plain.word_sources is None and plain.prev_text_map is None
    att = explain(be, _clip(), patch_s=0.5, n_bands=2, transcript="one two", prev_text="before", word_sources=True, prev_text_map=True)
    assert [w["word"] for w in att.word_sources] == [w["word"] for w in att.words]
    assert att.prev_text_map.shape == (2, att.n_prompt_tokens - 1)
    with pytest.raises(ValueError, match="only returns text"):
        explain(_TextOnly(), _clip(), patch_s=0.5, n_bands=2, word_sources=True)
    with pytest.raises(ValueError, match="belongs to the word-sources mode"):
        explain(be, _clip(), patch_s=0.5, n_bands=2, transcript="one two", prev_text="before", prev_text_map=True)
    with pytest.raises(ValueError, match="needs earlier text"):
        explain(be, _clip(), patch_s=0.5, n_bands=2, transcript="one two", word_sources=True, prev_text_map=True)


def test_word_sources_are_saved_only_when_measured(tmp_path):
    be = _tiny_whisper()
    att = explain(be, _clip(), patch_s=0.5, n_bands=2, transcript="one two", prev_text="before", word_sources=True, prev_text_map=True)
    att.save(tmp_path / "a.npz")
    back = Attribution.load(tmp_path / "a.npz")
    assert back.word_sources == json.loads(json.dumps(att.word_sources)) and np.array_equal(back.prev_text_map, att.prev_text_map)
    explain(FakeBackend(), _wav(1.0), patch_s=0.5, n_bands=2).save(tmp_path / "b.npz")
    z = np.load(tmp_path / "b.npz")
    assert "prev_text_map" not in z.files and not {"word_sources", "prev_text_pieces"} & set(json.loads(str(z["meta"])))


def test_cli_writes_and_prints_the_word_sources(monkeypatch, tmp_path, capsys):
    import soundfile as sf

    import ways
    from ways.cli import main

    clip = tmp_path / "clip.wav"
    sf.write(clip, _clip(), 16000)
    monkeypatch.setattr(ways, "load_backend", lambda kind, model=None, **kw: _tiny_whisper())
    main(["explain", str(clip), "--out", str(tmp_path / "out"), "--patch", "0.5", "--bands", "2", "--transcript", "one two",
          "--prev-text", "said before", "--word-sources", "--prev-text-map"])
    doc = json.loads((tmp_path / "out/clip.json").read_text())
    assert [set(w) >= {"surprisal", "d_audio", "d_prev_text", "d_own_text", "prev_text_top"} for w in doc["word_sources"]] == [True, True]
    assert len(doc["word_sources"][0]["prev_text_top"]) == 2 and doc["summary"]["transcript_source"] == "given"
    assert "earlier words" in capsys.readouterr().out
    monkeypatch.setattr(ways, "load_backend", lambda kind, model=None, **kw: _TextOnly())
    with pytest.raises(SystemExit, match="only returns text"):
        main(["explain", str(clip), "--out", str(tmp_path / "out2"), "--backend", "openai-compat", "--word-sources"])
