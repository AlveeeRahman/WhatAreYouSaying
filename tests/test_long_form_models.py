"""Long-form decoding, exact replay and the whole-file scan (issue #15) on real Whisper weights. Needs the
cached whisper-tiny and whisper-base weights and the speech clips of the data folder (WAYS_DATA). Runs on
the CPU or the GPU.

The long input is built here from the data folder's clips with silence, pink noise (ways.testclip.pink)
and fixed seeds, so it is the same every run and no audio is committed."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from ways.backends.hf_whisper import HOP, FileFeatures
from ways.scan import precision_at_k, scan
from ways.testclip import pink
from ways.trace import Trace, Window, from_long_form, window_transcript

pytestmark = pytest.mark.slow
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("WAYS_DATA") or HERE.parents[1] / "ways-data")
PLANTED = "Remember to water the basil plants every Thursday."


def _clips(n):
    import soundfile as sf

    files = sorted((DATA / "audio").glob("id10288_*.wav"))
    if len(files) < n:
        pytest.skip("the speech clips of the data folder are not available")
    return [sf.read(f, dtype="float32")[0] for f in files[:n]]


def _backend(model):
    from ways import load_backend

    try:
        return load_backend("hf-whisper", model, device="cuda" if torch.cuda.is_available() else "cpu")
    except OSError:
        pytest.skip(f"{model} weights not cached")


@pytest.fixture(scope="module")
def long_file():
    """About 92 s: twelve clips, each followed by 0.7 s of faint noise."""
    rng = np.random.default_rng(0)
    parts = []
    for c in _clips(12):
        parts += [c, (0.003 * rng.standard_normal(int(0.7 * 16000))).astype(np.float32)]
    return np.concatenate(parts)


@pytest.fixture(scope="module")
def tiny():
    return _backend("openai/whisper-tiny")


def test_the_long_form_report_is_transformers_decode_window_by_window(tiny, long_file):
    lf = tiny.decode_windows(long_file, keep_features=True)
    assert lf.text == tiny.transcribe_long(long_file)
    kept = [t for w in lf.windows for t in w.output_ids[:w.kept]]
    assert tiny.proc.tokenizer.decode(kept, skip_special_tokens=True).strip() == lf.text
    for w, nxt in zip(lf.windows, lf.windows[1:], strict=False):
        assert nxt.start_s == pytest.approx(w.end_s) or nxt.start_s == pytest.approx(w.segments[-1]["end_s"])
    assert any(abs(w.start_s / 30 - round(w.start_s / 30)) > 1e-6 for w in lf.windows)
    sp = tiny.special_ids()
    lengths = [w.prompt_ids.index(sp["sot"]) for w in lf.windows]
    assert max(lengths) == 1 + 223
    history, start = [], list(tiny.start_tokens()[:-1])
    for prev, w in zip(lf.windows, lf.windows[1:], strict=False):
        history += [t for s in prev.segments for t in (s["tokens"][:-1] if len(s["tokens"]) > 2 and s["tokens"][-2] >= sp["timestamp_begin"] else s["tokens"])]
        assert w.prompt_ids == [sp["prev"]] + history[-223:] + start
    for w in lf.windows:
        fa, fb = round(w.start_s * 100), round(w.end_s * 100)
        feats, _ = FileFeatures(tiny.proc.feature_extractor, long_file, fa, fb)(long_file[None, fa * HOP:fb * HOP])
        assert torch.equal(feats, w.features)
        tr, _ = window_transcript(tiny, Window(start_s=w.start_s, end_s=w.end_s, prompt_ids=w.prompt_ids, output_ids=w.output_ids))
        assert tr.ids.tolist() == w.prompt_ids + w.output_ids


def test_a_forced_fallback_samples_real_speech_and_repeats_with_its_seed(tiny, long_file):
    runs = [tiny.decode_windows(long_file, temperature_fallback=True, seed=s, logprob_threshold=-0.2) for s in (7, 7, 8)]
    a, b, c = runs
    assert any(w.temperature > 0 for w in a.windows)
    assert [w.output_ids for w in a.windows] == [w.output_ids for w in b.windows] and a.text == b.text
    assert [w.output_ids for w in a.windows] != [w.output_ids for w in c.windows]
    for w in a.windows:
        assert [t["temperature"] for t in w.attempts] == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0][:len(w.attempts)]
        assert all(t["fallback"] == (t["compression_ratio"] > 2.4 or t["avg_logprob"] < -0.2) for t in w.attempts if not t["skipped"])


def _planted_file(be):
    """A constructed long input: three clips (window 0), then 8 s of pink noise and a fourth clip (window 1).
    Window 1's earlier text is window 0's text plus PLANTED, and its output writes PLANTED over the noise
    before the fourth clip's own transcript."""
    c = _clips(7)
    s1 = np.concatenate([np.concatenate([x, np.zeros(3200, np.float32)]) for x in c[:3]])
    s1 = s1[:len(s1) // HOP * HOP]
    level = float(np.sqrt(np.mean(s1 ** 2)))
    noise = pink(16000 * 8, np.random.default_rng(15)) * level * 10 ** (-25 / 20)
    wav = np.concatenate([s1, noise, c[6]]).astype(np.float32)
    tok, sp = be.proc.tokenizer, be.special_ids()
    ts, t0, start = sp["timestamp_begin"], len(s1) / 16000, list(be.start_tokens()[:-1])
    first, real = be.transcribe(s1).text, be.transcribe(c[6]).text.strip()
    enc = lambda text: tok.encode(" " + text, add_special_tokens=False)
    w0 = Window(start_s=0.0, end_s=t0, prompt_ids=start, output_ids=[ts] + enc(first) + [ts + round(t0 / 0.02)])
    w1 = Window(start_s=t0, end_s=len(wav) / 16000, prompt_ids=[int(x) for x in be.prompt_ids(first + " " + PLANTED)[0]] + start,
                output_ids=[ts] + enc(PLANTED) + [ts + 400, ts + 400] + enc(real) + [ts + 850])
    return wav, Trace(windows=[w0, w1], features="file"), t0


@pytest.mark.parametrize("model", ["openai/whisper-tiny", "openai/whisper-base"])
def test_the_scan_ranks_planted_words_above_the_real_ones(model):
    be = _backend(model)
    wav, trace, t0 = _planted_file(be)
    res = scan(be, wav, trace)
    k = len(PLANTED.split())
    planted = lambda r: r["window"] == 1 and r["start_s"] is not None and r["start_s"] < t0 + 8.0
    assert sum(planted(r) for r in res.ranked) == k
    p = precision_at_k(res.ranked, planted, k)
    print(f"{model}: precision at k = {k}: {p:.3f}")
    assert p == 1.0, [(r["word"], round(r["score"], 2)) for r in res.ranked[:k + 2]]


def test_ways_scan_decodes_and_ranks_a_whole_file(tiny, long_file, tmp_path, monkeypatch):
    import soundfile as sf

    import ways
    from ways.cli import main

    sf.write(tmp_path / "long.wav", long_file, 16000, subtype="FLOAT")
    monkeypatch.setattr(ways, "load_backend", lambda kind, model=None, **kw: tiny)
    main(["scan", str(tmp_path / "long.wav"), "--out", str(tmp_path / "s"), "--trace-out", str(tmp_path / "t.json")])
    doc = json.loads((tmp_path / "s" / "long_scan.json").read_text())
    lf = tiny.decode_windows(long_file)
    assert [w["start_s"] for w in doc["windows"]] == [w.start_s for w in lf.windows] and doc["features"] == "file"
    scores = [r["score"] for r in doc["words"]]
    assert scores == sorted(scores, reverse=True) and len(scores) > 100
    again = scan(tiny, long_file, from_long_form(lf))
    assert [r["word"] for r in again.ranked] == [r["word"] for r in doc["words"]]
