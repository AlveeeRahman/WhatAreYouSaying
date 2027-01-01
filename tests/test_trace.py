"""Temperature fallback, decoding traces, exact window replay and the whole-file scan (issue #15), on the
CPU with no downloaded weights.

The model is a tiny randomly initialised Whisper (see test_prompt_and_given) with a hand-written
generation config, so transformers' long-form generate runs for real and only the weights are made up.
Its output is noise, which is what a fallback test needs: a window that fails its checks."""
import json

import numpy as np
import pytest
import torch
from test_prompt_and_given import EOT, SOT_PREV, START, _tiny_whisper

from ways import explain
from ways.backends.hf_whisper import FALLBACK_TEMPERATURES, HOP, FileFeatures, raw_log_mel, text_compression_ratio
from ways.scan import precision_at_k, scan, write
from ways.trace import (
    SCHEMA,
    Trace,
    TraceError,
    Window,
    from_case,
    from_dict,
    from_long_form,
    load,
    replay_features,
    timestamp_tokens,
    window_transcript,
    word_segments,
)

TS = 50364
"""<|0.00|> in the vocabulary of the multilingual Whisper models before large-v3."""


def _long_form_whisper(max_new_tokens=40):
    from transformers import GenerationConfig

    be = _tiny_whisper()
    be.model.generation_config = GenerationConfig(
        decoder_start_token_id=50258, pad_token_id=EOT, bos_token_id=EOT, eos_token_id=EOT, no_timestamps_token_id=50363,
        prev_sot_token_id=SOT_PREV, is_multilingual=True, lang_to_id={"<|en|>": 50259}, task_to_id={"transcribe": 50359, "translate": 50358},
        suppress_tokens=[1, 2, 7, 8, 9, 10, 14, 25, 50358, 50359, 50360, 50361, 50362], begin_suppress_tokens=[220, EOT],
        max_initial_timestamp_index=50, max_new_tokens=max_new_tokens)
    be.language = "en"
    return be


def _noise(seconds, seed=0):
    return (0.05 * np.random.default_rng(seed).standard_normal(int(16000 * seconds))).astype(np.float32)


def _brute_force(fe, wav, fa, fb):
    """The window's encoder input the long way: the whole (changed) file through the feature extractor, cut
    to the window and padded with zeros, as transformers' long-form generate does."""
    f = fe(wav, sampling_rate=16000, return_tensors="pt", truncation=False, padding="longest").input_features
    seg = f[:, :, fa:fb]
    return torch.nn.functional.pad(seg, (0, 3000 - seg.shape[-1]))


@pytest.fixture(scope="module")
def decoded():
    be = _long_form_whisper()
    wav = _noise(65.0)
    runs = [be.decode_windows(wav, temperature_fallback=True, seed=11, logprob_threshold=0.0, keep_features=True) for _ in range(2)]
    other = be.decode_windows(wav, temperature_fallback=True, seed=12, logprob_threshold=0.0)
    greedy = be.decode_windows(wav, keep_features=True)
    return be, wav, runs, other, greedy


def test_the_fallback_re_decodes_at_higher_temperatures_and_a_seed_repeats_it(decoded):
    be, wav, (a, b), other, _ = decoded
    assert len(a.windows) >= 2
    for w in a.windows:
        temps = [t["temperature"] for t in w.attempts]
        assert temps == list(FALLBACK_TEMPERATURES[:len(temps)]) and len(temps) > 1
        assert w.temperature == temps[-1] > 0.0
    assert [w.output_ids for w in a.windows] == [w.output_ids for w in b.windows]
    assert [w.attempts for w in a.windows] == [w.attempts for w in b.windows] and a.text == b.text
    assert [w.output_ids for w in a.windows] != [w.output_ids for w in other.windows]


def test_each_decision_follows_whispers_rule_from_the_reported_numbers():
    be = _long_form_whisper()
    wav = _noise(40.0, seed=3)
    for thresholds in (dict(logprob_threshold=0.0), dict(compression_ratio_threshold=1.0), dict(), dict(no_speech_threshold=0.0)):
        lf = be.decode_windows(wav, temperature_fallback=True, seed=0, **thresholds)
        crt, lpt, nst = (lf.settings[k] for k in ("compression_ratio_threshold", "logprob_threshold", "no_speech_threshold"))
        for w in lf.windows:
            for i, t in enumerate(w.attempts):
                silent = t["no_speech_prob"] > nst and t["avg_logprob"] < lpt
                assert t["skipped"] == silent
                assert t["fallback"] == ((t["compression_ratio"] > crt or t["avg_logprob"] < lpt) and not silent)
                assert t["compression_ratio"] == pytest.approx(text_compression_ratio(be.proc.tokenizer.decode([x for x in t["output_ids"] if x < EOT]).strip()))
                if i < len(w.attempts) - 1:
                    assert t["fallback"]
            assert w.skipped == w.attempts[-1]["skipped"]
    assert lf.settings["temperatures"] == list(FALLBACK_TEMPERATURES)


def test_without_fallback_the_decode_is_greedy_and_the_same_as_transcribe_long(decoded):
    be, wav, _, _, greedy = decoded
    assert all(w.temperature == 0.0 and len(w.attempts) == 1 and w.no_speech_prob is None for w in greedy.windows)
    assert all(w.compression_ratio is not None and w.avg_logprob is not None for w in greedy.windows)
    assert greedy.text == be.transcribe_long(wav)
    assert be.transcribe_long(wav, temperature_fallback=True, seed=11) == be.decode_windows(wav, temperature_fallback=True, seed=11).text
    assert not any(k in be.model.__dict__ for k in ("generate_with_fallback", "_need_fallback", "_retrieve_segment", "_retrieve_compression_ratio"))


def _long_form_text(be, wav, **kw):
    """transformers' long-form generate called directly, with nothing of WAYS in between."""
    f = be.long_form_features(wav)
    with torch.no_grad():
        out = be.model.generate(f.input_features, attention_mask=f.attention_mask, language="en", task="transcribe", return_timestamps=True,
                                condition_on_prev_tokens=True, **kw)
    seq = out["sequences"] if isinstance(out, dict) else out
    return be.proc.tokenizer.decode(seq[0], skip_special_tokens=True).strip()


def test_beam_search_is_transformers_beam_decode_and_width_one_is_the_greedy_decode():
    be = _long_form_whisper()
    wav = _noise(65.0, seed=6)
    beam = be.decode_windows(wav, beam_size=3)
    assert len(beam.windows) >= 2 and beam.settings == dict(temperature_fallback=False, seed=None, beam_size=3)
    assert all(len(w.attempts) == 1 and w.attempts[0]["num_beams"] == 3 for w in beam.windows)
    assert beam.text == _long_form_text(be, wav, num_beams=3) == be.transcribe_long(wav, beam_size=3)
    greedy, one = be.decode_windows(wav), be.decode_windows(wav, beam_size=1)
    assert one.settings == greedy.settings and [w.attempts for w in one.windows] == [w.attempts for w in greedy.windows] and one.text == greedy.text
    assert "num_beams" not in greedy.windows[0].attempts[0] and "beam_size" not in greedy.settings
    for bad in (0, -2, 2.5):
        with pytest.raises(ValueError, match="beam_size must be a whole number"):
            be.decode_windows(wav, beam_size=bad)


def test_beam_search_keeps_its_width_in_every_window_after_a_fallback():
    """transformers sets num_beams to 1 when a window starts sampling and does not set it back. Without
    WAYS setting it again, every window after the first fallback would run its temperature-0 attempt greedily."""
    be = _long_form_whisper()
    wav = _noise(65.0)
    runs = [be.decode_windows(wav, temperature_fallback=True, seed=11, logprob_threshold=0.0, beam_size=3) for _ in range(2)]
    lf = runs[0]
    assert len(lf.windows) >= 2 and lf.windows[0].temperature > 0.0
    for w in lf.windows:
        assert [t["num_beams"] for t in w.attempts] == [3 if t["temperature"] == 0.0 else 1 for t in w.attempts]
        assert w.attempts[0]["temperature"] == 0.0 and len(w.attempts) > 1
        assert all(t["no_speech_prob"] is None or 0.0 <= t["no_speech_prob"] <= 1.0 for t in w.attempts)
    assert lf.settings["beam_size"] == 3 and lf.settings["temperature_fallback"]
    assert [w.attempts for w in runs[0].windows] == [w.attempts for w in runs[1].windows] and runs[0].text == runs[1].text


def test_a_beam_attempt_reports_the_log_probability_its_decision_used():
    be = _long_form_whisper()
    wav = _noise(40.0, seed=3)
    for thresholds in (dict(logprob_threshold=0.0), dict(compression_ratio_threshold=1.0), dict(), dict(logprob_threshold=-50.0)):
        lf = be.decode_windows(wav, temperature_fallback=True, seed=0, beam_size=2, **thresholds)
        crt, lpt, nst = (lf.settings[k] for k in ("compression_ratio_threshold", "logprob_threshold", "no_speech_threshold"))
        for w in lf.windows:
            for t in w.attempts:
                silent = t["no_speech_prob"] > nst and t["avg_logprob"] < lpt
                assert t["skipped"] == silent
                assert t["fallback"] == ((t["compression_ratio"] > crt or t["avg_logprob"] < lpt) and not silent)


def test_windows_follow_long_form_seeking_and_carry_the_earlier_text(decoded):
    be, wav, (a, _), _, greedy = decoded
    for lf in (a, greedy):
        starts = [w.start_s for w in lf.windows]
        assert starts[0] == 0.0 and all(x < y for x, y in zip(starts, starts[1:], strict=False))
        assert all(w.end_s == pytest.approx(min(w.start_s + 30.0, len(wav) // HOP / 100)) for w in lf.windows)
    assert any(abs(s / 30.0 - round(s / 30.0)) > 1e-6 for s in [w.start_s for w in greedy.windows])
    history = []
    for prev, w in zip(greedy.windows, greedy.windows[1:], strict=False):
        assert sum(len(s["tokens"]) for s in prev.segments) == prev.kept and prev.output_ids[:prev.kept] == [t for s in prev.segments for t in s["tokens"]]
        history += [t for s in prev.segments for t in (s["tokens"][:-1] if len(s["tokens"]) > 2 and s["tokens"][-2] >= TS else s["tokens"])]
        assert w.prompt_ids == [SOT_PREV] + history[-223:] + START[:-1]
    for w in a.windows[1:]:
        assert w.prompt_ids == START[:-1]


def test_file_features_are_what_the_decoder_received(decoded):
    be, wav, (a, _), _, greedy = decoded
    fe = be.proc.feature_extractor
    for w in a.windows + greedy.windows:
        fa, fb = round(w.start_s * 100), round(w.end_s * 100)
        ff = FileFeatures(fe, wav, fa, fb)
        piece = wav[fa * HOP:min(fb * HOP, len(wav))]
        feats, mask = ff(piece[None])
        assert torch.equal(feats, w.features) and int(mask.sum()) == fb - fa


@pytest.mark.parametrize("change", ["silence", "loud", "same"])
@pytest.mark.parametrize("where", ["first", "middle", "last"])
def test_file_features_of_a_changed_window_match_the_whole_file_recomputed(change, where):
    from transformers import WhisperFeatureExtractor

    fe = WhisperFeatureExtractor()
    wav = _noise(71.337, seed=5)
    n = len(wav) // HOP
    fa, fb = dict(first=(0, 3000), middle=(2350, 5350), last=(n - 1234, n))[where]
    a, b = fa * HOP, min(fb * HOP, len(wav))
    span = {"silence": np.zeros(b - a, np.float32), "loud": 20 * wav[a:b], "same": wav[a:b]}[change]
    changed = wav.copy()
    changed[a:b] = span
    got, _ = FileFeatures(fe, wav, fa, fb)(np.stack([span, wav[a:b]]))
    assert torch.allclose(got[0:1], _brute_force(fe, changed, fa, fb), atol=1e-6, rtol=0)
    assert torch.allclose(got[1:2], _brute_force(fe, wav, fa, fb), atol=1e-6, rtol=0)


def test_the_raw_log_mel_is_the_extractors_before_its_clamp():
    from transformers import WhisperFeatureExtractor

    fe = WhisperFeatureExtractor()
    wav = _noise(7.3, seed=9)
    raw = raw_log_mel(fe, wav[None])[0]
    want = fe(wav, sampling_rate=16000, return_tensors="pt", truncation=False, padding="longest").input_features[0]
    assert torch.equal((torch.maximum(raw, raw.max() - 8.0) + 4.0) / 4.0, want)


def test_a_trace_round_trips_and_replays_the_exact_tokens(decoded, tmp_path):
    be, wav, (a, _), _, _ = decoded
    trace = from_long_form(a, model="tiny-random", audio="noise.wav")
    trace.save(tmp_path / "t.json")
    back = load(tmp_path / "t.json")
    assert back.to_dict() == json.loads(json.dumps(trace.to_dict())) and back.features == "file"
    d = json.loads((tmp_path / "t.json").read_text())
    assert d["schema"] == SCHEMA and set(d["windows"][0]) >= {"start_s", "end_s", "prompt_ids", "output_ids", "temperature", "compression_ratio",
                                                               "avg_logprob", "no_speech_prob", "attempts"}
    for w in back.windows:
        tr, how = window_transcript(be, w)
        assert how == dict(prompt_from="ids", output_from="ids", prompt_tokens=len(w.prompt_ids))
        assert tr.ids.tolist() == w.prompt_ids + w.output_ids
        out = np.asarray(w.output_ids)
        assert tr.token_ids().tolist() == out[out < EOT].tolist()
        assert all(p + 1 >= len(w.prompt_ids) for p in tr.keep)
        stamps = timestamp_tokens(be, w, offset_s=w.start_s)
        assert [s["id"] for s in stamps] == [t for t in w.output_ids if t >= TS] and all(tr.ids[len(w.prompt_ids) + s["k"]] == s["id"] for s in stamps)
        assert stamps[0]["s"] == pytest.approx(w.start_s + (stamps[0]["id"] - TS) * 0.02)
        assert len(word_segments(tr, len(w.prompt_ids), stamps)) == len(tr.group_words())


def test_replay_is_teacher_forced_and_scores_only_the_output_tokens(decoded, monkeypatch):
    be, wav, (a, _), _, _ = decoded
    trace = from_long_form(a)
    w = trace.windows[1]
    start, end = trace.span(1, len(wav) / 16000)

    def no_decoding(*args, **kw):
        raise AssertionError("replay decoded")
    monkeypatch.setattr(be.model, "generate", no_decoding)
    with replay_features(be, trace, wav, start, end):
        tr, _ = window_transcript(be, w)
        att = explain(be, wav, patch_s=1.0, n_bands=1, transcript=tr, start=start, end=end, word_sources=True)
        feats, _ = be.features(wav[None, round(start * 16000):round(end * 16000)])
    assert torch.equal(feats, a.windows[1].features)
    out = np.asarray(w.output_ids)
    assert att.token_ids == out[out < EOT].tolist() and att.transcript_source == "trace" and att.n_prompt_tokens == tr.n_prompt
    ids = torch.as_tensor(tr.ids)
    with torch.no_grad():
        lp = torch.log_softmax(be.model(input_features=a.windows[1].features, decoder_input_ids=ids[None, :-1]).logits[0].float(), -1)
    assert np.allclose(att.surprisal0, [-float(lp[p, ids[p + 1]]) for p in tr.keep], atol=1e-5)


def test_text_windows_are_tokenised_and_say_so():
    be = _long_form_whisper()
    w = Window(start_s=0.0, end_s=10.0, prompt_text=" ".join("w" * (1 + k % 9) for k in range(400)), output_text="one three")
    tr, how = window_transcript(be, w)
    assert how["prompt_from"] == how["output_from"] == "text" and how["tokenised"] == ["prompt", "output"]
    assert tr.n_prompt == 1 + 223 and tr.ids[tr.n_prompt:tr.n_prompt + 4].tolist() == START and tr.token_ids().tolist() == [103, 105]
    stamped = Window(start_s=0.0, end_s=10.0, prompt_text="before", output_ids=[TS, 21, 22, TS + 50, EOT])
    tr, how = window_transcript(be, stamped)
    assert how["tokenised"] == ["prompt"] and tr.ids[tr.n_prompt:tr.n_prompt + 3].tolist() == START[:-1] and tr.token_ids().tolist() == [21, 22]
    tr, how = window_transcript(be, Window(start_s=0.0, end_s=5.0, output_text="one"))
    assert how["prompt_from"] == "none" and tr.n_prompt == 0


def _trace(**window):
    return dict(schema=SCHEMA, windows=[dict(dict(start_s=0.0, end_s=10.0, prompt_ids=[50258, 50259, 50359], output_ids=[TS, 21, EOT]), **window)])


@pytest.mark.parametrize("doc,message", [
    (dict(windows=[]), "no \"schema\" key"),
    (dict(schema="ways-trace/2", windows=[]), "unsupported trace schema"),
    (dict(schema=SCHEMA, windows=[]), "has no windows"),
    (dict(schema=SCHEMA, windows={"0": {}}), "has no windows"),
    (dict(schema=SCHEMA, features="mel", windows=[{}]), "not \"file\" or \"window\""),
    (_trace(start_s=5.0, end_s=5.0), "not a stretch of audio"),
    (_trace(end_s=31.0), "at most 30 s"),
    (_trace(output_ids="[1, 2]"), "is a string"),
    (_trace(prompt_ids=[1, -2]), "non-negative integers"),
    (_trace(output_ids=None), "neither output_ids nor output_text"),
    (_trace(temperature="hot"), "temperature is not a number"),
    (dict(schema=SCHEMA, windows=[dict(end_s=3.0, output_text="a")]), "has no start_s"),
    ([1, 2], "a trace is a JSON object"),
])
def test_a_malformed_trace_is_refused_with_its_reason(doc, message):
    with pytest.raises(TraceError, match=message):
        from_dict(doc)


def test_a_trace_that_does_not_fit_the_model_or_the_audio_is_refused(tmp_path):
    be = _long_form_whisper()
    bad = [([50362, 11, 50258, 50259, 50360], "do not start with <|startofprev|>"), ([SOT_PREV, 11, 50259, 50359], "no <|startoftranscript|>"),
           ([50258, 50259, 50360], "no task token"), ([50258, 50259, 50359, 11], "text tokens after <|startoftranscript|>")]
    for prompt, message in bad:
        with pytest.raises(ValueError, match=message):
            be.transcript_from_ids(prompt, [TS, 21, EOT])
    with pytest.raises(ValueError, match="before their end"):
        be.transcript_from_ids(START[:-1], [21, EOT, 22])
    with pytest.raises(ValueError, match="no text token"):
        be.transcript_from_ids(START[:-1], [TS, TS + 1, EOT])
    with pytest.raises(ValueError, match="outside"):
        be.transcript_from_ids(START[:-1], [60000])
    trace = from_dict(_trace())
    with pytest.raises(TraceError, match="window 3 is not in this trace"):
        trace.window(3)
    with pytest.raises(TraceError, match="after the end of the audio"):
        trace.span(0, 9.0)
    assert trace.span(0, 9.99) == (0.0, 9.99)
    (tmp_path / "x.json").write_text("{not json")
    with pytest.raises(TraceError, match="not valid JSON"):
        load(tmp_path / "x.json")
    off = from_dict(dict(_trace(start_s=0.5), features="file"))
    with pytest.raises(TraceError, match="10 ms frames"):
        replay_features(be, off, _noise(12.0), 0.505, 10.0)


def test_the_single_window_case_adapter():
    case = dict(window_in_session_s=[102.02, 132.02], temperature=1.0, model="some decoder", prompt_ids=json.dumps([SOT_PREV, 11, 12] + START[:-1]),
                output_ids=[TS, 21, 22, TS + 100], earlier_text="ignored when ids are given", decoding=dict(beam_size=5))
    t = from_dict(case)
    assert t.source_format == "single-window case" and t.features == "window" and t.audio_start_s == 102.02
    w = t.window(0)
    assert w.prompt_ids == [SOT_PREV, 11, 12] + START[:-1] and w.output_ids == [TS, 21, 22, TS + 100] and w.temperature == 1.0
    assert t.span(0, 30.0) == (0.0, pytest.approx(30.0)) and t.decoding == dict(beam_size=5)
    assert t.span(0, 29.995)[1] == 29.995
    text_only = from_case(dict(earlier_text="before", output_text="one three"))
    assert text_only.window(0).prompt_text == "before" and text_only.window(0).end_s == 30.0 and text_only.span(0, 24.0) == (0.0, 24.0)
    with pytest.raises(TraceError, match="does not hold a JSON list"):
        from_case(dict(output_ids="[1, 2"))
    with pytest.raises(TraceError, match="not \\[start, end\\]"):
        from_case(dict(output_ids=[1], window_in_session_s=[1.0]))


def _planted(be, wav_window, prompt_text, planted, real):
    """A window whose earlier text holds `planted` and whose output writes it before `real`."""
    tok = be.proc.tokenizer
    prompt = list(be.prompt_ids(prompt_text)[0]) + START[:-1]
    out = [TS] + tok.encode(" " + planted) + [TS + 100, TS + 100] + tok.encode(" " + real) + [TS + 200, EOT]
    return Window(start_s=0.0, end_s=len(wav_window) / 16000, prompt_ids=[int(x) for x in prompt], output_ids=[int(x) for x in out])


def test_the_scan_ranks_by_the_documented_score_and_writes_both_files(tmp_path):
    be = _long_form_whisper()
    wav = _noise(20.0, seed=2)
    w = _planted(be, wav, "aa bbb cccc", "aa bbb", "dddd e")
    trace = Trace(windows=[w, Window(start_s=10.0, end_s=20.0, output_text="ff", extra=dict(skipped=True))])
    res = scan(be, wav, trace)
    assert [r["rank"] for r in res.ranked] == list(range(1, 5)) and [n["scored"] for n in res.windows] == [True, False]
    assert all(r["score"] == pytest.approx(r["d_prev_text"] - r["d_audio"]) for r in res.ranked)
    assert [r["score"] for r in res.ranked] == sorted((r["score"] for r in res.ranked), reverse=True)
    assert {r["start_s"] for r in res.ranked if r["word"] in ("t102", "t103")} == {0.0} and precision_at_k(res.ranked, lambda r: True, 2) == 1.0
    csv_path, json_path = write(res, tmp_path / "noise", dict(model="tiny-random"))
    lines = csv_path.read_text().splitlines()
    assert lines[0].startswith("rank,window,word") and len(lines) == 5
    doc = json.loads(json_path.read_text())
    assert "not a hallucination detector" in doc["what"] and doc["score"].startswith("d_prev_text - d_audio") and len(doc["words"]) == 4
    kept = Window(start_s=0.0, end_s=20.0, prompt_ids=w.prompt_ids, output_ids=w.output_ids, extra=dict(kept=4))
    res = scan(be, wav, Trace(windows=[kept]))
    assert [r["word"] for r in res.dropped] == ["t104", "t101"] and len(res.ranked) == 2


def test_the_cli_replays_a_trace_window_and_scans_a_trace(tmp_path, monkeypatch, capsys):
    import soundfile as sf

    import ways
    from ways.cli import main

    be = _long_form_whisper()
    monkeypatch.setattr(ways, "load_backend", lambda kind, model=None, **kw: be)
    monkeypatch.setattr("ways.backends.load_backend", lambda kind, model=None, **kw: be)
    wav = _noise(40.0, seed=4)
    sf.write(tmp_path / "long.wav", wav, 16000, subtype="FLOAT")
    lf = be.decode_windows(wav)
    from_long_form(lf, model="tiny-random").save(tmp_path / "t.json")
    main(["explain", str(tmp_path / "long.wav"), "--trace", str(tmp_path / "t.json"), "--window", "1", "--patch", "1.0", "--bands", "1",
          "--word-sources", "--out", str(tmp_path / "o")])
    doc = json.loads((tmp_path / "o" / "long_window1.json").read_text())
    w = lf.windows[1]
    assert doc["replay"]["window"] == 1 and doc["replay"]["features"] == "file" and doc["replay"]["prompt_from"] == "ids"
    assert doc["summary"]["start_s"] == pytest.approx(w.start_s) and doc["summary"]["transcript_source"] == "trace"
    assert [s["id"] for s in doc["replay"]["timestamp_tokens"]] == [t for t in w.output_ids if t >= TS] and doc["word_sources"]
    assert "trace window 1" in capsys.readouterr().out
    main(["scan", str(tmp_path / "long.wav"), "--trace", str(tmp_path / "t.json"), "--out", str(tmp_path / "s")])
    assert (tmp_path / "s" / "long_scan.csv").exists() and json.loads((tmp_path / "s" / "long_scan.json").read_text())["features"] == "file"
    main(["decode", str(tmp_path / "long.wav"), "--fallback", "--seed", "1", "--logprob-threshold", "0", "--trace-out", str(tmp_path / "f.json")])
    f = load(tmp_path / "f.json")
    assert f.decoding["temperature_fallback"] and all(x.temperature > 0 for x in f.windows)
    from ways.trace import audio_hash

    assert f.audio_sha256 == audio_hash(wav) and f.audio == "long.wav"
    capsys.readouterr()
    main(["decode", str(tmp_path / "long.wav"), "--trace", str(tmp_path / "f.json")])
    assert capsys.readouterr().out.strip().splitlines()[-1] == "text: " + be.decode_windows(wav, temperature_fallback=True, seed=1, logprob_threshold=0.0).text
    sf.write(tmp_path / "other.wav", _noise(40.0, seed=5), 16000, subtype="FLOAT")
    with pytest.raises(SystemExit, match="not the file the trace was decoded from"):
        main(["explain", str(tmp_path / "other.wav"), "--trace", str(tmp_path / "f.json"), "--window", "0", "--out", str(tmp_path / "x")])
    for args, message in ((["--window", "0"], "--window needs --trace"), (["--trace", str(tmp_path / "t.json"), "--start", "3"], "cannot be used with --start"),
                          (["--trace", str(tmp_path / "t.json")], "Choose one with --window"),
                          (["--trace", str(tmp_path / "t.json"), "--window", "9"], "window 9 is not in this trace")):
        with pytest.raises(SystemExit, match=message):
            main(["explain", str(tmp_path / "long.wav"), *args, "--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit, match="--fallback, --seed and --beam-size do not apply"):
        main(["scan", str(tmp_path / "long.wav"), "--trace", str(tmp_path / "t.json"), "--seed", "2"])
    with pytest.raises(SystemExit, match="--fallback, --seed and --beam-size do not apply"):
        main(["decode", str(tmp_path / "long.wav"), "--trace", str(tmp_path / "t.json"), "--beam-size", "5"])
    main(["decode", str(tmp_path / "long.wav"), "--beam-size", "2", "--trace-out", str(tmp_path / "b.json")])
    b = load(tmp_path / "b.json")
    assert b.decoding["beam_size"] == 2 and all(x.extra["attempts"][0]["num_beams"] == 2 for x in b.windows)
    with pytest.raises(SystemExit):
        main(["decode", str(tmp_path / "long.wav"), "--beam-size", "0"])


def test_the_cli_replays_a_single_window_case_on_its_own_audio(tmp_path, monkeypatch):
    import soundfile as sf

    import ways
    from ways.cli import main

    be = _long_form_whisper()
    monkeypatch.setattr(ways, "load_backend", lambda kind, model=None, **kw: be)
    wav = _noise(9.996, seed=6)
    sf.write(tmp_path / "case.wav", wav, 16000, subtype="FLOAT")
    case = dict(window_in_session_s=[50.0, 60.0], temperature=1.0, prompt_ids=json.dumps([SOT_PREV, 11, 12] + START[:-1]),
                output_ids=[TS, 21, 22, TS + 100, TS + 110, 23, TS + 300])
    (tmp_path / "case.json").write_text(json.dumps(case))
    main(["explain", str(tmp_path / "case.wav"), "--trace", str(tmp_path / "case.json"), "--patch", "1.0", "--bands", "1", "--word-sources",
          "--out", str(tmp_path / "o")])
    doc = json.loads((tmp_path / "o" / "case_window0.json").read_text())
    r = doc["replay"]
    assert r["format"] == "single-window case" and r["features"] == "window" and r["audio_start_s"] == 50.0 and r["temperature"] == 1.0
    assert [s["s"] for s in r["timestamp_tokens"]] == [0.0, 2.0, 2.2, 6.0] and r["prompt_tokens"] == 6
    assert doc["summary"]["end_s"] == pytest.approx(len(wav) / 16000) and [w["word"] for w in doc["word_sources"]] == ["t21", "t22", "t23"]
    seq = [SOT_PREV, 11, 12] + START[:-1] + case["output_ids"]
    tr, _ = window_transcript(be, from_case(case).window(0))
    assert tr.ids.tolist() == seq and tr.token_ids().tolist() == [21, 22, 23] and tr.n_prompt == 3
