"""Earlier text, given transcripts and word sources on the real models. Needs the cached whisper-tiny and
moonshine-base weights and the example clip from the data folder (WAYS_DATA)."""
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.slow]
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("WAYS_DATA") or HERE.parents[1] / "ways-data")
CLIP = os.environ.get("WAYS_TEST_CLIP") or str(DATA / "audio/id10288_FIxC_PNJNkc_00003.wav")
PREV = "Patient takes aspirin 81 milligrams every morning."


def _clip(seconds=8.0):
    import soundfile as sf

    if not Path(CLIP).exists():
        pytest.skip("test clip not available")
    wav, _ = sf.read(CLIP, dtype="float32")
    return wav[: int(seconds * 16000)]


def _backend(kind, model):
    from ways import load_backend

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return load_backend(kind, model)
    except Exception:
        pytest.skip(f"{model} weights not cached")


@pytest.mark.parametrize("prev", [None, PREV])
def test_whisper_scores_its_own_text_given_back_exactly_as_its_own_transcript(prev):
    be, wav = _backend("hf-whisper", "openai/whisper-tiny"), _clip()
    own = be.transcribe(wav, prev_text=prev) if prev else be.transcribe(wav)
    given = be.transcript_from_text(own.text, prev_text=prev, wav=wav)
    assert given.source == "given" and np.array_equal(own.ids, given.ids) and own.n_prompt == given.n_prompt
    assert np.allclose(own.times, given.times, atol=1e-4)
    S1, a1 = be.surprisal(wav[None], own)
    S2, a2 = be.surprisal(wav[None], given)
    assert np.allclose(S1, S2, atol=1e-5) and np.array_equal(a1, a2)
    assert all(own.ids[p + 1] < be.eot and p + 1 >= own.n_prompt + len(be.start_tokens()) for p in own.keep)


def test_whisper_prompt_comes_first_and_is_cut_to_223_tokens():
    be = _backend("hf-whisper", "openai/whisper-tiny")
    ids, used = be.prompt_ids(" ".join(f"word{k}" for k in range(400)))
    assert ids[0] == be.proc.tokenizer.convert_tokens_to_ids("<|startofprev|>") and len(ids) == 1 + be.prompt_limit == 224
    assert used.endswith("word399")
    tr = be.transcribe(_clip(), prev_text=PREV)
    assert tr.ids[0] == ids[0] and tr.ids[tr.n_prompt:tr.n_prompt + 4].tolist() == be.start_tokens()


def test_whisper_long_form_text_of_the_audio_before_a_stretch():
    from ways.attribution import prev_text_before

    be, wav = _backend("hf-whisper", "openai/whisper-tiny"), _clip()
    gap = np.zeros(16000, np.float32)
    long = np.concatenate([wav, gap] * int(np.ceil(42 / (len(wav) / 16000 + 1))))
    one = len(be.transcribe(wav).text.split())
    text = prev_text_before(be, long, start=len(long) / 16000 - 1.0)
    assert len(long) / 16000 > 40 and len(text.split()) > 4 * one


def test_moonshine_given_text_round_trip_and_no_earlier_text():
    be, wav = _backend("hf-moonshine", "UsefulSensors/moonshine-base"), _clip()
    own = be.transcribe(wav)
    given = be.transcript_from_text(own.text)
    assert np.array_equal(own.ids, given.ids)
    assert np.allclose(be.surprisal(wav[None], own)[0], be.surprisal(wav[None], given)[0], atol=1e-5)
    with pytest.raises(ValueError, match="no input for earlier text"):
        be.transcribe(wav, prev_text=PREV)
    with pytest.raises(ValueError, match="no input for earlier text"):
        be.transcript_from_text(own.text, prev_text=PREV)


@pytest.mark.parametrize("kind,model", [("hf-whisper", "openai/whisper-tiny"), ("hf-moonshine", "UsefulSensors/moonshine-base")])
def test_word_sources_on_the_real_models(kind, model):
    from ways.backends.base import Transcript
    from ways.sources import without_prompt, word_sources

    be, wav = _backend(kind, model), _clip()
    tr = be.transcribe(wav, prev_text=PREV) if kind == "hf-whisper" else be.transcribe(wav)
    S, _ = be.surprisal(wav[None], tr)
    assert np.abs(be.score_sequences(be.encode(wav), [tr.ids], [tr.keep])[0] - S[0]).max() < 1e-3
    ws = word_sources(be, tr, wav=wav)
    assert [w["word"] for w in ws.words] == [w["word"] for w in tr.group_words()]
    assert abs(ws.words[0]["d_own_text"]) < 1e-3
    assert np.median([w["d_audio"] for w in ws.words]) > 0, "taking the audio away made the spoken words more likely"
    if kind == "hf-whisper":
        ids, keep = without_prompt(tr)
        plain, _ = be.surprisal(wav[None], Transcript(ids=ids, keep=keep, pieces=tr.pieces, text=tr.text))
        by_word = [float((plain[0][w["toks"]] - S[0][w["toks"]]).sum()) for w in ws.words]
        assert np.allclose([w["d_prev_text"] for w in ws.words], by_word, atol=1e-2)
    else:
        assert all(w["d_prev_text"] is None for w in ws.words)

