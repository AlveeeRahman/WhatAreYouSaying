"""Command line.

  ways explain clip.wav --backend hf-whisper --model openai/whisper-base --out out/
  ways explain clip.wav --backend hf-moonshine --model UsefulSensors/moonshine-base --out out/
  ways explain clip.wav --backend openai-compat --base-url http://localhost:8000/v1 --model openai/whisper-large-v3 --out out/
  ways explain clip.wav --transcript "the words you want scored" --prev-text "what was said before" --out out/
  ways explain long.wav --start 120 --end 150 --prev-text-auto --out out/     # a stretch of a long file, with Whisper's earlier text
  ways explain clip.wav --light --out out/   # whisper-tiny on the CPU with a coarse grid, for small laptops
  ways explain clip.wav --prev-text "what was said before" --word-sources --out out/   # per word: audio, earlier text, earlier words
  ways explain long.wav --trace trace.json --window 3 --word-sources --out out/   # replay one window of a decoding trace exactly
  ways decode long.wav --fallback --seed 0 --trace-out trace.json   # long-form decoding with temperature fallback, every window reported
  ways scan long.wav --fallback --seed 0 --out out/   # every window's word sources, words ranked by earlier-text over audio support
  ways tools                                 # the registered tools; --schema prints their JSON schemas
  ways sound-token clip.wav --backend hf-whisper=openai/whisper-base --backend hf-moonshine=UsefulSensors/moonshine-base --aadd --out out/clip
  ways aud-cam clip.wav --backend hf-whisper=openai/whisper-base --aadd --granular --out out/clip
  ways quality clip.wav                      # AADD v3 degradation timeline, 20 ms
  ways latent clip.wav --backend hf-whisper --model openai/whisper-base --aadd --figure --out out/

Are You Lying features (pip install "whatareyousaying[ayl]"), the same commands as `ayl`:
  ways ayl info                              # what AYL measures and what it keeps (nothing)
  ways ayl card-test --rounds 20             # the spoken card test from the microphone, in memory
"""
import argparse
import json
from pathlib import Path

import numpy as np


def _load(path):
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(1)
    if sr != 16000:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav.astype(np.float32)


LIGHT = dict(model="openai/whisper-tiny", patch=0.2, bands=4, batch=8)
"""The --light preset: whisper-tiny on the CPU, 200 ms patches, 4 bands, 8 erased clips per batch."""
LIGHT_FIGURE_WIDTHS = (10.0, 12.0, 14.0, 16.0)
"""With --light, the figure grows wider in these steps (inches) when its word labels crowd. Four bands put
more labels at the same height than eight."""
DEFAULTS = dict(patch=0.1, bands=8, batch=64)


def _text_arg(text, path, what):
    """One of --X or --X-file, read as UTF-8."""
    if text is not None and path is not None:
        raise SystemExit(f"ways explain: give --{what} or --{what}-file, not both")
    if path is not None:
        return Path(path).read_text(encoding="utf-8").strip()
    return text


def _settings(a):
    """Resolve --light against the flags given on the command line (a given flag always wins)."""
    light = a.light
    for key, value in DEFAULTS.items():
        if getattr(a, key) is None:
            setattr(a, key, LIGHT[key] if light else value)
    if a.model is None and light and a.backend == "hf-whisper":
        a.model = LIGHT["model"]
    return a


def cmd_explain(a):
    from . import explain, load_backend
    from .attribution import cut, prev_text_before
    from .metrics import clip_summary, token_summary

    a = _settings(a)
    transcript = _text_arg(a.transcript, a.transcript_file, "transcript")
    prev = _text_arg(a.prev_text, a.prev_text_file, "prev-text")
    if prev is not None and a.prev_text_auto:
        raise SystemExit("ways explain: give --prev-text, --prev-text-file or --prev-text-auto, not two of them")
    if a.trace is not None or a.window is not None:
        return _explain_trace(a, transcript, prev)
    wav = _load(a.audio)
    kw = {}
    if a.backend == "openai-compat":
        kw = dict(base_url=a.base_url, route=a.route)
    else:
        if a.revision:
            kw["revision"] = a.revision
        if a.light:
            kw["device"] = "cpu"
    added = (a.light or transcript is not None or prev is not None or a.prev_text_auto or a.start is not None or a.end is not None
             or a.word_sources or a.prev_text_map)
    try:
        be = load_backend(a.backend, a.model, **kw)
        start, end = a.start, a.end
        limit = getattr(be, "max_seconds", None)
        if start is not None and end is None and limit is not None:
            end = min(len(wav) / 16000, start + limit)
        if a.prev_text_auto:
            prev = prev_text_before(be, wav, start or 0.0, log=print)
        piece, _ = cut(wav, start, end)
        att = explain(be, wav, patch_s=a.patch, n_bands=a.bands, batch=a.batch, log=print if a.verbose else None,
                      transcript=transcript, prev_text=prev, start=start, end=end, word_sources=a.word_sources,
                      prev_text_map=a.prev_text_map)
    except ValueError as e:
        if not added:
            raise
        raise SystemExit(f"ways explain: {e}") from None
    probs = None
    if a.aadd:
        from .quality import Quality

        probs = Quality(a.aadd_model).frames(piece)
    rows = token_summary(att, probs)
    summ = clip_summary(att, rows, probs)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.audio).stem
    if start is not None or end is not None:
        stem = f"{stem}_{att.offset_s:g}-{att.offset_s + att.duration:g}s"
    att.save(out / f"{stem}.npz")
    doc = dict(summary=summ, tokens=rows)
    if att.word_sources is not None:
        doc["word_sources"] = _word_rows(att)
    (out / f"{stem}.json").write_text(json.dumps(doc, indent=1, default=float))
    if probs is not None:
        np.save(out / f"{stem}_aadd.npy", probs)
    if a.figure:
        from .plots import clip_figure

        clip_figure(att, probs, piece, out / f"{stem}.png", title=f"{stem}  ·  {att.model}",
                    **(dict(widths=LIGHT_FIGURE_WIDTHS) if a.light else {}))
    print(json.dumps(summ, indent=1, default=float))
    if att.prev_text:
        print("earlier text:", att.prev_text)
    print("transcript:" if att.transcript_source == "model" else "given transcript:", att.text)
    for r in rows:
        print(f"  {r['k']:3d} {r['piece']!r:16} top {r.get('top_centre_s', float('nan')):5.2f}s band {r.get('top_band', -1)} "
              f"share {r.get('top_share', float('nan')):.2f} focus {r.get('focus_ratio', float('nan')):.2f}")
    if att.word_sources is not None:
        print("word sources, the rise in surprisal (nats) when one source is taken away:")
        print(f"  {'word':16} {'surprisal':>9} {'audio':>8} {'earlier text':>12} {'earlier words':>13}")
        for w in att.word_sources:
            prev = "-" if w["d_prev_text"] is None else f"{w['d_prev_text']:.2f}"
            print(f"  {w['word'][:16]:16} {w['surprisal']:9.2f} {w['d_audio']:8.2f} {prev:>12} {w['d_own_text']:13.2f}")


def _explain_trace(a, transcript, prev):
    """ways explain --trace T --window N: score window N of a decoding trace exactly (ways.trace)."""
    from . import explain, load_backend
    from .attribution import cut
    from .metrics import clip_summary, token_summary
    from .trace import TraceError, load, replay_features, timestamp_tokens, window_transcript

    if a.trace is None:
        raise SystemExit("ways explain: --window needs --trace")
    given = [f for f, v in (("--transcript", transcript), ("--prev-text", prev), ("--prev-text-auto", a.prev_text_auto),
                            ("--start", a.start), ("--end", a.end)) if v not in (None, False)]
    if given:
        raise SystemExit(f"ways explain: --trace gives the window's span, earlier text and transcript, so it cannot be used with {', '.join(given)}")
    if a.backend != "hf-whisper":
        raise SystemExit("ways explain: --trace replays a Whisper decoder, so it needs the hf-whisper backend")
    try:
        trace = load(a.trace)
        n = a.window if a.window is not None else (0 if len(trace.windows) == 1 else None)
        if n is None:
            raise TraceError(f"this trace has {len(trace.windows)} windows. Choose one with --window.")
        w = trace.window(n)
        wav = _load(a.audio)
        start, end = trace.span(n, len(wav) / 16000)
        piece, _ = cut(wav, start, end)
        kw = dict(revision=a.revision) if a.revision else {}
        if a.light:
            kw["device"] = "cpu"
        be = load_backend(a.backend, a.model, **kw)
        with replay_features(be, trace, wav, start, end):
            tr, how = window_transcript(be, w, wav=piece)
            att = explain(be, wav, patch_s=a.patch, n_bands=a.bands, batch=a.batch, log=print if a.verbose else None, transcript=tr,
                          start=start, end=end, word_sources=a.word_sources, prev_text_map=a.prev_text_map)
    except ValueError as e:
        raise SystemExit(f"ways explain: {e}") from None
    probs = None
    if a.aadd:
        from .quality import Quality

        probs = Quality(a.aadd_model).frames(piece)
    rows = token_summary(att, probs)
    summ = clip_summary(att, rows, probs)
    replay = dict(trace=Path(a.trace).name, format=trace.source_format, window=n, start_s=w.start_s, end_s=w.end_s,
                  audio_start_s=trace.audio_start_s, features=trace.features, temperature=w.temperature, trace_model=w.model or trace.model,
                  scoring_model=be.model_id, **how, timestamp_tokens=timestamp_tokens(be, w, offset_s=start) if w.output_ids is not None else [])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(a.audio).stem}_window{n}"
    att.save(out / f"{stem}.npz")
    doc = dict(summary=summ, replay=replay, tokens=rows)
    if att.word_sources is not None:
        doc["word_sources"] = _word_rows(att)
    (out / f"{stem}.json").write_text(json.dumps(doc, indent=1, default=float))
    if probs is not None:
        np.save(out / f"{stem}_aadd.npy", probs)
    if a.figure:
        from .plots import clip_figure

        clip_figure(att, probs, piece, out / f"{stem}.png", title=f"{stem}  ·  {att.model}", **(dict(widths=LIGHT_FIGURE_WIDTHS) if a.light else {}))
    print(json.dumps(summ, indent=1, default=float))
    print(f"trace window {n}: {w.start_s:g} to {w.end_s:g} s, prompt from {how['prompt_from']}, output from {how['output_from']}"
          + (f" (tokenised by WAYS: {', '.join(how['tokenised'])})" if how.get("tokenised") else "") + f", features {trace.features}")
    if replay["trace_model"] and replay["trace_model"] != be.model_id:
        print(f"note: the trace was decoded by {replay['trace_model']} and is scored by {be.model_id}")
    if att.prev_text:
        print("earlier text:", att.prev_text)
    print("transcript:", att.text)
    if att.word_sources is not None:
        _print_sources(att.word_sources)


def _print_sources(words):
    print("word sources, the rise in surprisal (nats) when one source is taken away:")
    print(f"  {'word':16} {'surprisal':>9} {'audio':>8} {'earlier text':>12} {'earlier words':>13}")
    for w in words:
        prev = "-" if w["d_prev_text"] is None else f"{w['d_prev_text']:.2f}"
        print(f"  {w['word'][:16]:16} {w['surprisal']:9.2f} {w['d_audio']:8.2f} {prev:>12} {w['d_own_text']:13.2f}")


def _fallback_args(a) -> dict:
    return dict(temperature_fallback=a.fallback, seed=a.seed, compression_ratio_threshold=a.compression_ratio_threshold,
                logprob_threshold=a.logprob_threshold, no_speech_threshold=a.no_speech_threshold)


def _long_form_trace(a, be, wav):
    """The trace of ways decode and ways scan: read from --trace, or decoded here."""
    from .trace import from_long_form, load

    if getattr(a, "trace", None):
        if a.fallback or a.seed is not None:
            raise SystemExit(f"ways {a.cmd}: --trace gives the windows, so --fallback and --seed do not apply")
        return load(a.trace)
    lf = be.decode_windows(wav, **_fallback_args(a))
    return from_long_form(lf, model=be.model_id, audio=Path(a.audio).name, wav=wav)


def _window_table(trace):
    print(f"  {'window':>6} {'start':>8} {'end':>8} {'T':>4} {'ratio':>6} {'logprob':>8} {'no speech':>9}  text")
    for i, w in enumerate(trace.windows):
        e = w.extra

        def num(v, f):
            return "-" if v is None else format(v, f)
        flag = " (skipped)" if e.get("skipped") else ""
        print(f"  {i:6d} {w.start_s:8.2f} {w.end_s:8.2f} {num(w.temperature, '4.1f')} {num(e.get('compression_ratio'), '6.2f')} "
              f"{num(e.get('avg_logprob'), '8.2f')} {num(e.get('no_speech_prob'), '9.2f')}{flag}")


def cmd_decode(a):
    """Long-form decoding of a whole file, with or without temperature fallback, and its trace."""
    from . import load_backend
    from .trace import TraceError

    wav = _load(a.audio)
    be = load_backend("hf-whisper", a.model, **(dict(revision=a.revision) if a.revision else {}))
    try:
        trace = _long_form_trace(a, be, wav)
    except TraceError as e:
        raise SystemExit(f"ways decode: {e}") from None
    if a.trace_out:
        trace.save(a.trace_out)
    _window_table(trace)
    tok = be.proc.tokenizer
    used = [w for w in trace.windows if not w.extra.get("skipped")]
    if all(w.output_ids is not None for w in used):
        ids = [t for w in used for t in (w.output_ids if w.extra.get("kept") is None else w.output_ids[:w.extra["kept"]])]
        text = tok.decode(ids, skip_special_tokens=True).strip()
    else:
        text = " ".join(w.output_text.strip() if w.output_ids is None else tok.decode(w.output_ids, skip_special_tokens=True).strip() for w in used)
    print("text:", text)


def cmd_scan(a):
    """Word sources over every window of a long file, ranked (ways.scan)."""
    from . import load_backend
    from .scan import SCORE, scan, write
    from .trace import TraceError

    wav = _load(a.audio)
    be = load_backend("hf-whisper", a.model, **(dict(revision=a.revision) if a.revision else {}))
    try:
        trace = _long_form_trace(a, be, wav)
        if a.trace_out:
            trace.save(a.trace_out)
        res = scan(be, wav, trace, log=print if a.verbose else None)
    except (TraceError, ValueError) as e:
        raise SystemExit(f"ways scan: {e}") from None
    meta = dict(model=be.model_id, audio=Path(a.audio).name, trace=Path(a.trace).name if a.trace else None, features=trace.features,
                decoding=trace.decoding)
    csv_path, json_path = write(res, Path(a.out) / Path(a.audio).stem, meta)
    _window_table(trace)
    print(f"ranked {len(res.ranked)} words by {SCORE}. This is a list of words to check, not a hallucination detector.")
    print(f"  {'rank':>4} {'window':>6} {'start':>7} {'score':>7} {'audio':>7} {'earlier text':>12}  word")
    for r in res.ranked[:a.top]:
        t = "-" if r["start_s"] is None else f"{r['start_s']:.2f}"
        prev = "-" if r["d_prev_text"] is None else f"{r['d_prev_text']:.2f}"
        print(f"  {r['rank']:4d} {r['window']:6d} {t:>7} {r['score']:7.2f} {r['d_audio']:7.2f} {prev:>12}  {r['word']}")
    print(f"wrote {csv_path} and {json_path}")


def _word_rows(att, top=3):
    """The word sources for the JSON file. With the earlier-text map, each word also lists the earlier-text
    tokens whose removal raises its surprisal most (the full map is in the npz file)."""
    rows = [dict(w) for w in att.word_sources]
    if att.prev_text_map is not None:
        for w, m in zip(rows, np.asarray(att.prev_text_map), strict=True):
            best = np.argsort(-m, kind="stable")[:top]
            w["prev_text_top"] = [dict(j=int(j), piece=att.prev_text_pieces[j], d=float(m[j])) for j in best]
    return rows


def cmd_latent(a):
    """Per-layer Grad-CAM and spill-over for one clip (white-box backends only)."""
    from . import load_backend
    from .latent import latent_view

    if not a.aadd and not a.window:
        raise SystemExit("ways latent needs --aadd or --window: without a degraded stretch there is nothing to erase")
    wav = _load(a.audio)
    be = load_backend(a.backend, a.model, **(dict(revision=a.revision) if a.revision else {}))
    probs = None
    if a.aadd:
        from .quality import Quality

        probs = Quality(a.aadd_model).frames(wav)
    window = tuple(a.window) if a.window else None
    r = latent_view(be, wav, probs=probs, window=window)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.audio).stem
    np.savez_compressed(out / f"{stem}_latent.npz", cam=r.cam, shift=r.shift, degraded=r.degraded, loudness_db=r.loudness_db)
    (out / f"{stem}_latent.json").write_text(json.dumps(r.to_dict(), indent=1, default=float))
    if a.figure:
        from .figure import latent_figure
        from .quality import CLASSES

        latent_figure(wav, 16000, quality=probs, quality_classes=CLASSES if probs is not None and probs.shape[1] == 12 else None,
                      cam=r.cam, shift=r.shift, degraded=r.degraded, loudness_db=r.loudness_db, summary=r.summary,
                      model_name=r.model, title=f"{stem}  ·  {r.model}", out=out / f"{stem}_latent.png")
    print(f"{r.model}: {r.layers} layers, {r.n_frames} frames, degraded share {r.degraded.mean():.0%}")
    for s in r.summary:
        print(f"  layer {s['layer']:2d}  spill-over outside {s['shift_out']:.3f}  shift inside {s['shift_in']:.3f}  "
              f"CAM focus {s['cam_focus']:.2f}  rho(loud) {s['rho_loud']:+.2f}")


def cmd_tool(a):
    """Any registered tool: `ways <tool> clip.wav ...` through ways.tools.call."""
    from .tools import call, get

    tool = get(a.cmd)
    given = bool(a.backend)
    a.backend = a.backend or ["hf-whisper=openai/whisper-base"]
    specs = [b.split("=", 1) if "=" in b else [b, None] for b in a.backend]
    kw = dict(audio=a.audio, aadd=a.aadd, out=a.out, title=a.title)
    if a.window:
        kw["window"] = a.window
    props = tool.parameters.get("properties", {})
    if "backends" in props:
        if given or "default" not in props["backends"]:
            kw["backends"] = specs
    elif "backend" in props:
        kw["backend"] = specs[0]
    if "wer_reference" in props and a.reference:
        kw["wer_reference"] = a.reference
    if "granular" in props:
        kw["granular"] = a.granular
    if "tokens" in props:
        kw["tokens"] = a.tokens
    for key in ("title", "window"):
        if key not in props:
            kw.pop(key, None)
    print(call(a.cmd, **kw).to_json())


def cmd_tools(a):
    """List the registered tools, or print their function-calling schemas."""
    from .tools import schema_json, tools

    if a.schema:
        print(schema_json())
        return
    for t in tools():
        box = "white-box backends" if t.needs_white_box else "any backend"
        print(f"{t.name:14} {box:20} {t.summary}")


def cmd_quality(a):
    from .quality import Quality, intervals

    wav = _load(a.audio)
    probs = Quality(a.aadd_model).frames(wav)
    fl = (probs >= 0.5).any(1)
    print(f"{len(probs)} frames of 20 ms, {fl.mean():.0%} flagged at p >= 0.5")
    for name, s, e, pk in intervals(probs):
        print(f"  {name:13} {s:6.2f}-{e:6.2f} s  peak {pk:.2f}")
    if a.out:
        np.save(a.out, probs)


def _ayl(argv):
    """`ways ayl ...` runs the Are You Lying features, which ship in the `ayl` package of this distribution."""
    try:
        from ayl.cli import main as ayl_main
    except ImportError as e:
        raise SystemExit("ways ayl: the Are You Lying features need the ayl extra: pip install \"whatareyousaying[ayl]\"") from e
    return ayl_main(argv)


def main(argv=None):
    import sys

    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ["ayl"]:
        return _ayl(args[1:])
    p = argparse.ArgumentParser(prog="ways", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ayl", help="Are You Lying features: the spoken card test and its measures (see `ways ayl --help`)")
    e = sub.add_parser("explain", help="per-token erasure attribution for one clip")
    e.add_argument("audio")
    e.add_argument("--backend", default="hf-whisper", choices=["hf-whisper", "hf-moonshine", "openai-compat"])
    e.add_argument("--model", default=None)
    e.add_argument("--revision", default=None, help="Hugging Face commit of the model (hf-* backends); default: latest")
    e.add_argument("--base-url", default="http://localhost:8000/v1")
    e.add_argument("--route", default="transcriptions", choices=["transcriptions", "chat"])
    e.add_argument("--patch", type=float, default=None, help="patch length in seconds (multiple of 0.01), default 0.1")
    e.add_argument("--bands", type=int, default=None, help="frequency bands, default 8")
    e.add_argument("--batch", type=int, default=None, help="erased clips scored at once, default 64")
    e.add_argument("--light", action="store_true",
                   help="small-laptop preset: whisper-tiny on the CPU, --patch 0.2 --bands 4 --batch 8 (a flag you give wins)")
    e.add_argument("--transcript", default=None, help="score this text instead of the model's own transcript (white-box backends)")
    e.add_argument("--transcript-file", default=None, help="the same, read from a UTF-8 text file")
    e.add_argument("--prev-text", default=None, help="earlier text the decoder reads before the transcript, as Whisper's prompt (hf-whisper)")
    e.add_argument("--prev-text-file", default=None, help="the same, read from a UTF-8 text file")
    e.add_argument("--prev-text-auto", action="store_true",
                   help="take the earlier text from the audio before --start, transcribed the way Whisper's long-form mode does (hf-whisper)")
    e.add_argument("--start", type=float, default=None, help="score the stretch from this second of the file")
    e.add_argument("--end", type=float, default=None, help="to this second (default: --start plus the model's window, 30 s for Whisper)")
    e.add_argument("--word-sources", action="store_true",
                   help="per word, the rise in surprisal when the audio, the earlier text or the words before it are taken away (white-box backends)")
    e.add_argument("--prev-text-map", action="store_true",
                   help="with --word-sources and earlier text: per word, the rise when each earlier-text token is taken away")
    e.add_argument("--trace", default=None, help="a decoding trace (ways-trace/1 or a single-window case): score one of its windows exactly (hf-whisper)")
    e.add_argument("--window", type=int, default=None, help="with --trace: the window to score, counted from 0")
    e.add_argument("--aadd", action="store_true", help="also run AADD and report the noise-focus ratio")
    e.add_argument("--aadd-model", default="v3")
    e.add_argument("--figure", action="store_true")
    e.add_argument("--out", default="ways_out")
    e.add_argument("-v", "--verbose", action="store_true")
    e.set_defaults(fn=cmd_explain)
    for name, help_text, fn in (("decode", "long-form decoding of a whole file, every window reported (hf-whisper)", cmd_decode),
                                ("scan", "word sources for every long-form window, words ranked by earlier-text over audio support (hf-whisper)", cmd_scan)):
        d = sub.add_parser(name, help=help_text)
        d.add_argument("audio")
        d.add_argument("--model", default="openai/whisper-base")
        d.add_argument("--revision", default=None)
        d.add_argument("--trace", default=None, help="use the windows of this decoding trace instead of decoding")
        d.add_argument("--fallback", action="store_true", help="Whisper's temperature fallback (0.0, 0.2, ... 1.0), greedy without it")
        d.add_argument("--seed", type=int, default=None, help="seed for the sampling of the fallback")
        d.add_argument("--compression-ratio-threshold", type=float, default=2.4, help="with --fallback, default 2.4")
        d.add_argument("--logprob-threshold", type=float, default=-1.0, help="with --fallback, default -1.0")
        d.add_argument("--no-speech-threshold", type=float, default=0.6, help="with --fallback, default 0.6")
        d.add_argument("--trace-out", default=None, help="write the windows as a ways-trace/1 file")
        if name == "scan":
            d.add_argument("--top", type=int, default=20, help="ranked words to print, default 20 (the files hold all)")
            d.add_argument("--out", default="ways_out")
            d.add_argument("-v", "--verbose", action="store_true")
        d.set_defaults(fn=fn)
    l = sub.add_parser("latent", help="per-layer Grad-CAM and spill-over under erasure of the degraded audio (white-box backends)")
    l.add_argument("audio")
    l.add_argument("--backend", default="hf-whisper", choices=["hf-whisper", "hf-moonshine"])
    l.add_argument("--model", default=None)
    l.add_argument("--revision", default=None)
    l.add_argument("--aadd", action="store_true", help="erase the stretches AADD flags; without it give --window")
    l.add_argument("--aadd-model", default="v3")
    l.add_argument("--window", type=float, nargs=2, metavar=("START_S", "END_S"), help="erase this stretch instead of AADD's flags")
    l.add_argument("--figure", action="store_true")
    l.add_argument("--out", default="ways_out")
    l.set_defaults(fn=cmd_latent)
    from .tools import tools as registered_tools
    for tool in registered_tools():
        t = sub.add_parser(tool.name, help=tool.summary.split(". ")[0].rstrip("."))
        t.add_argument("audio")
        t.add_argument("--backend", action="append", default=None, metavar="KIND=MODEL",
                       help="hf-whisper=openai/whisper-base (repeat for several where the tool takes a list); hf-moonshine=UsefulSensors/moonshine-base")
        t.add_argument("--aadd", action="store_true", help="run AADD v3 to find degraded audio")
        t.add_argument("--window", type=float, nargs=2, metavar=("START_S", "END_S"), help="a known damaged span instead of AADD's flags")
        t.add_argument("--reference", default=None, help="human transcript, to report WER (tools that take wer_reference)")
        t.add_argument("--granular", action="store_true", help="also write each lane as its own figure (tools that take granular)")
        t.add_argument("--tokens", action="store_true", help="also compute Grad-CAM per token (tools that take tokens)")
        t.add_argument("--title", default=None)
        t.add_argument("--out", default="ways_out/clip")
        t.set_defaults(fn=cmd_tool)
    ls = sub.add_parser("tools", help="list the registered tools, or --schema for their function-calling schemas")
    ls.add_argument("--schema", action="store_true")
    ls.set_defaults(fn=cmd_tools)
    q = sub.add_parser("quality", help="AADD degradation timeline for one clip")
    q.add_argument("audio")
    q.add_argument("--aadd-model", default="v3")
    q.add_argument("--out", default=None)
    q.set_defaults(fn=cmd_quality)
    a = p.parse_args(args)
    from .quality import MissingAADD

    try:
        a.fn(a)
    except MissingAADD as e:
        raise SystemExit(f"ways {a.cmd}: {e}") from None


if __name__ == "__main__":
    main()
