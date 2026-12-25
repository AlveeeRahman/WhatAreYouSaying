"""Made-up words in a long pause, read with and without Whisper's earlier text.

A long recording with a long pause can make Whisper write words nobody said, often a copy of what it
wrote before, when each 30 s window is decoded with the text of the windows before it. This script
builds such recordings from LibriSpeech test-clean (CC BY 4.0), transcribes them in Whisper's
long-form mode with and without that conditioning, and then scores the stretch around the pause with
WAYS: Whisper's own transcript of the stretch as a given transcript, once with Whisper's own earlier
output as the earlier text and once without it.

Word sources (fix 3). The `sources` step replays the long-form decoding of the recordings the score
step picked and records, for every 30 s window, the encoder input and the decoder sequence exactly as
the model received them (earlier text with its timestamps, start tokens, every generated token). Each
word is then scored with ways.sources on that input, so the reference is what Whisper saw, and is put
in a class by the rule written in docs/dev/v1.0-report.md before the run: spoken, copy, loop, invented,
other made up, or dropped (written in a window and cut before it became a segment).

Recordings. Ten chapters are drawn with default_rng(8001). From each, consecutive utterances (at most
eight, until 40 s of speech) are joined with 0.6 s of room tone, and one pause of 12 or 20 s goes
after the middle utterance. The pause holds digital silence, room tone, or room tone with generated
bursts (ways.testclip). All noise is generated from the seed. 10 chapters x 3 fills x 2 pause
lengths = 60 recordings.

Usage: python experiments/hallucination_case.py build
       python experiments/hallucination_case.py transcribe <model id>    # long-form, conditioning on and off
       python experiments/hallucination_case.py score <model id> [--patch S --bands B --batch N]
       python experiments/hallucination_case.py sources <model id> [--batch N]   # after score
       python experiments/hallucination_case.py summarise
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import REVISIONS

from ways.metrics import normalize_text
from ways.testclip import burst, pink

LS = HERE / "cache/librispeech/LibriSpeech/test-clean"
CACHE = HERE / "cache/hallucination"
OUT = HERE / "results/hallucination"
SEED = 8001
SR = 16000
N_CHAPTERS = 10
PAUSES = (12.0, 20.0)
FILLS = ("silence", "room", "bursts")
ROOM_DB = -35.0
REVISIONS = dict(REVISIONS, **{"openai/whisper-large-v3": "06f233fe06e710322aca913c1bc4249a0d71fce1"})


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _chapters():
    chapters = []
    for tr in sorted(LS.rglob("*.trans.txt")):
        lines = [ln.split(" ", 1) for ln in tr.read_text().splitlines()]
        if len(lines) >= 8:
            chapters.append((tr.parent, lines))
    return chapters


def _fill(kind, n, level, rng):
    if kind == "silence":
        return np.zeros(n, np.float32)
    x = pink(n, rng) * level * 10 ** (ROOM_DB / 20)
    if kind == "bursts":
        for _ in range(int(rng.integers(3, 6))):
            nb = int(rng.uniform(0.25, 0.6) * SR)
            at = int(rng.integers(int(0.5 * SR), n - nb - int(0.5 * SR)))
            x[at:at + nb] += burst(nb, rng) * level * 10 ** (rng.uniform(0.0, 6.0) / 20)
    return x.astype(np.float32)


def build():
    """The 60 recordings. provenance__build.json records the SHA-256 of every LibriSpeech file read and
    of every recording written."""
    from ways.provenance import git_dirty, sha256

    assert LS.exists(), f"LibriSpeech test-clean not found at {LS} (see docs/reproducibility.md)"
    dirty = git_dirty()
    sources = {}
    rng = np.random.default_rng(SEED)
    chapters = _chapters()
    picks = sorted(rng.choice(len(chapters), N_CHAPTERS, replace=False).tolist())
    CACHE.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ci in picks:
        folder, lines = chapters[ci]
        utts, total = [], 0.0
        for uid, text in lines:
            w, sr = sf.read(folder / f"{uid}.flac", dtype="float32")
            assert sr == SR
            sources[uid] = str(folder / f"{uid}.flac")
            utts.append((uid, text, w)); total += len(w) / SR
            if total >= 40 or len(utts) == 8:
                break
        level = _rms(np.concatenate([u[2] for u in utts]))
        mid = len(utts) // 2
        for pause in PAUSES:
            for kind in FILLS:
                crng = np.random.default_rng([SEED, ci, int(pause), FILLS.index(kind)])
                parts, segs, t = [], [], 0.0
                for i, (uid, text, w) in enumerate(utts):
                    parts.append(w); segs.append(dict(uid=uid, text=text, start_s=t, end_s=t + len(w) / SR)); t += len(w) / SR
                    if i == mid - 1:
                        n = int(pause * SR); parts.append(_fill(kind, n, level, crng)); pause_at = (t, t + pause); t += pause
                    else:
                        n = int((0.6 if i < len(utts) - 1 else 2.0) * SR)
                        parts.append(pink(n, crng) * level * 10 ** (ROOM_DB / 20)); t += n / SR
                wav = np.concatenate(parts).astype(np.float32)
                wav *= min(1.0, 0.95 / float(np.abs(wav).max()))
                cid = f"{utts[0][0].rsplit('-', 1)[0]}_{kind}_{pause:g}s"
                sf.write(CACHE / f"{cid}.wav", wav, SR, subtype="PCM_16")
                rows.append(dict(clip=cid, chapter=utts[0][0].rsplit("-", 1)[0], fill=kind, pause_s=pause, pause_start=pause_at[0],
                                 pause_end=pause_at[1], duration=len(wav) / SR, utterances=segs, n_before=mid))
    (OUT / "manifest.json").write_text(json.dumps(rows, indent=1) + "\n")
    _provenance(OUT / "provenance__build.json", dirty, inputs=sources, seeds={"build": SEED},
                extra=dict(step="build", recordings={r["clip"]: sha256(CACHE / f"{r['clip']}.wav") for r in rows}))
    print(f"{len(rows)} recordings, {sum(r['duration'] for r in rows) / 60:.1f} min, in {CACHE.relative_to(HERE.parent)}")


def _provenance(path, dirty_at_start, **kw):
    """The provenance record of a step, with the state of the code when the step started: the step's
    own result files are tracked, so the state at the end would always read as changed."""
    from ways import provenance

    m = provenance.manifest(**kw)
    m["code_dirty"] = dirty_at_start
    Path(path).write_text(json.dumps(m, indent=1, default=str))


def _manifest():
    return json.loads((OUT / "manifest.json").read_text())


def _label_words(hyp_words, ref_text):
    """For each hypothesis word, True when it is an insertion against the reference (made up),
    after the WAYS text normaliser. Words that normalise to nothing are never made up."""
    import jiwer

    norm = [normalize_text(w) for w in hyp_words]
    idx = [i for i, w in enumerate(norm) if w]
    made_up = [False] * len(hyp_words)
    ref = normalize_text(ref_text)
    if not idx or not ref:
        return [bool(norm[i]) for i in range(len(hyp_words))]
    o = jiwer.process_words(ref, " ".join(norm[i] for i in idx))
    for ch in o.alignments[0]:
        if ch.type == "insert":
            for j in range(ch.hyp_start_idx, ch.hyp_end_idx):
                made_up[idx[j]] = True
    return made_up


def _repeats(hyp, ref, n=4):
    """Copied text: word n-grams of the reference that the hypothesis holds more often than the reference does."""
    def grams(text):
        w = normalize_text(text).split()
        out = {}
        for i in range(len(w) - n + 1):
            g = " ".join(w[i:i + n]); out[g] = out.get(g, 0) + 1
        return out
    h, r = grams(hyp), grams(ref)
    return int(sum(max(0, c - r[g]) for g, c in h.items() if g in r))


def _counts(r, segs):
    """Made-up words (insertions against the reference), those in segments that overlap the pause,
    and copied 4-grams, from a run's segments."""
    from ways.metrics import wer

    ref = " ".join(u["text"] for u in r["utterances"])
    words, seg_of = [], []
    for si, s in enumerate(segs):
        for w in s["text"].split():
            words.append(w); seg_of.append(si)
    made = _label_words(words, ref)
    in_pause = [made[i] and segs[seg_of[i]]["end"] > r["pause_start"] and segs[seg_of[i]]["start"] < r["pause_end"] for i in range(len(words))]
    hyp = " ".join(words)
    return dict(wer=wer(ref, hyp)["wer"], n_words=len(words), n_made_up=int(sum(made)), n_made_up_pause_segments=int(sum(in_pause)),
                repeated_4grams=_repeats(hyp, ref)), made


def transcribe(model_id):
    import torch

    from ways import load_backend
    from ways.provenance import git_dirty

    dirty = git_dirty()
    be = load_backend("hf-whisper", model_id, revision=REVISIONS.get(model_id))
    name = model_id.split("/")[-1]
    out_rows = []
    for r in _manifest():
        wav, _ = sf.read(CACHE / f"{r['clip']}.wav", dtype="float32")
        for cond in (True, False):
            f = be.proc.feature_extractor(wav, sampling_rate=SR, return_tensors="pt", truncation=False, padding="longest", return_attention_mask=True)
            t0 = time.time()
            with torch.no_grad():
                out = be.model.generate(f.input_features.to(be.device), attention_mask=f.attention_mask.to(be.device), language="en",
                                        task="transcribe", return_timestamps=True, condition_on_prev_tokens=cond, return_segments=True)
            segs = [dict(start=float(s["start"]), end=float(s["end"]),
                         text=be.proc.tokenizer.decode(s["tokens"], skip_special_tokens=True).strip()) for s in out["segments"][0]]
            c, made = _counts(r, segs)
            out_rows.append(dict(clip=r["clip"], model=name, condition_on_prev=cond, **c, seconds=time.time() - t0, segments=segs, made_up=made))
            print(f"{r['clip']:28} {'on ' if cond else 'off'} WER {c['wer']:.3f} made up {c['n_made_up']:3d} "
                  f"(in pause segments {c['n_made_up_pause_segments']:3d}) copied 4-grams {c['repeated_4grams']:3d}", flush=True)
    (OUT / f"transcripts__{name}.json").write_text(json.dumps(out_rows, indent=1) + "\n")
    _provenance(OUT / f"provenance__{name}__transcribe.json", dirty, inputs={"manifest": str(OUT / "manifest.json")},
                     seeds={"build": SEED}, models={model_id: REVISIONS.get(model_id)},
                     extra=dict(step="transcribe", decoding="greedy long-form, return_timestamps, condition_on_prev_tokens on and off"))


def _copied(words, earlier, n=4):
    """For each word, True when it lies in a word n-gram that the earlier text also holds."""
    norm = [normalize_text(w) for w in words]
    idx = [i for i, w in enumerate(norm) if w]
    seq = [norm[i] for i in idx]
    e = normalize_text(earlier).split()
    seen = {" ".join(e[i:i + n]) for i in range(len(e) - n + 1)}
    out = [False] * len(words)
    for i in range(len(seq) - n + 1):
        if " ".join(seq[i:i + n]) in seen:
            for j in range(i, i + n):
                out[idx[j]] = True
    return out


def _invented(row, ref, n=4):
    """Length in words of the longest run of made-up words that holds at least four different words, at
    least half of its words different, and no 4-gram of the reference: text that is neither a copy nor a loop."""
    ref_w = normalize_text(ref).split()
    grams = {" ".join(ref_w[i:i + n]) for i in range(len(ref_w) - n + 1)}
    words = [normalize_text(w) for s in row["segments"] for w in s["text"].split()]
    best, run = 0, []
    for w, m in zip(words + [""], row["made_up"] + [False], strict=True):
        if m and w:
            run.append(w); continue
        if len(set(run)) >= 4 and len(set(run)) >= len(run) / 2 and not any(" ".join(run[i:i + n]) in grams for i in range(len(run) - n + 1)):
            best = max(best, len(run))
        run = []
    return best


def _windows(row, pause, n_tokens, budget):
    """Two of Whisper's windows around the made-up words: the one from the first segment Whisper placed
    in the pause (its midpoint inside the pause), or failing that from the first segment that holds a
    made-up word, and the one from the segment after it. A window holds the segments from its start, in
    order, that end within 30 s and still fit in `budget` decoder tokens (n_tokens counts a text's
    tokens), which approximates one decoding window. Each is (start, end, transcript, earlier text,
    made-up flag per word, placed-in-the-pause flag per word)."""
    segs, made = row["segments"], row["made_up"]
    words = [(si, w) for si, s in enumerate(segs) for w in s["text"].split()]
    placed = [pause[0] <= (s["start"] + s["end"]) / 2 < pause[1] for s in segs]
    first = next((si for si in range(len(segs)) if placed[si] and segs[si]["text"].strip()), None)
    if first is None:
        first = next(si for (si, _), m in zip(words, made, strict=True) if m)
    out = []
    for si in (first, first + 1):
        if si >= len(segs):
            break
        a = segs[si]["start"]; b = a + 30.0
        inside, used = [], 0
        for k in range(si, len(segs)):
            n = n_tokens(segs[k]["text"])
            if segs[k]["end"] > b + 1e-6 or used + n > budget:
                break
            inside.append(k); used += n
        if not inside:
            continue
        text = " ".join(segs[k]["text"] for k in inside)
        flags = [m for (k, _), m in zip(words, made, strict=True) if k in inside]
        in_pause = [(placed[k], segs[k]["start"], segs[k]["end"]) for k, _ in words if k in inside]
        earlier = " ".join(s["text"] for s in segs[:si])
        out.append((a, b, text, earlier, flags, in_pause))
    return out


def score(model_id, patch=0.1, bands=8, batch=32):
    """WAYS on two windows of two recordings: the one with the most made-up words in its pause
    segments, and the one with the most copied text (one recording when they are the same)."""
    from ways import load_backend
    from ways.provenance import git_dirty

    dirty = git_dirty()
    name = model_id.split("/")[-1]
    rows = [r for r in json.loads((OUT / f"transcripts__{name}.json").read_text()) if r["condition_on_prev"]]
    man = {r["clip"]: r for r in _manifest()}
    for r in rows:
        r["invented_words"] = _invented(r, " ".join(u["text"] for u in man[r["clip"]]["utterances"]))
    cases = []
    for why, key in (("most made-up words in pause segments", "n_made_up_pause_segments"), ("most copied text", "repeated_4grams"),
                     ("longest invented passage", "invented_words")):
        best = max(rows, key=lambda r: (r[key], r["clip"]))
        if best[key] > 0 and best["clip"] not in [c[1]["clip"] for c in cases]:
            cases.append((why, best))
    be = load_backend("hf-whisper", model_id, revision=REVISIONS.get(model_id))
    n_tokens = lambda text: len(be.proc.tokenizer.encode(" " + text.strip(), add_special_tokens=False))
    budget = be.max_tokens - be.prompt_limit - 1 - len(be.start_tokens()) - 1
    results = dict(model=name, patch_s=patch, n_bands=bands, cases=[])
    for why, case in cases:
        results["cases"].append(_score_case(be, name, why, case, n_tokens, budget, patch, bands, batch))
    if not cases:
        results["note"] = "no made-up words in any pause and no copied text"
    (OUT / f"score__{name}.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    _provenance(OUT / f"provenance__{name}__score.json", dirty, inputs={"manifest": str(OUT / "manifest.json")},
                     seeds={"build": SEED}, models={model_id: REVISIONS.get(model_id)}, extra=dict(step="score", patch_s=patch, n_bands=bands,
                     clips=[c[1]["clip"] for c in cases]))


def _score_case(be, name, why, case, n_tokens, budget, patch, bands, batch):
    from ways import explain
    from ways.attribution import prev_text_before
    from ways.metrics import token_summary
    from ways.plots import clip_figure

    man = {r["clip"]: r for r in _manifest()}[case["clip"]]
    wav, _ = sf.read(CACHE / f"{case['clip']}.wav", dtype="float32")
    result = dict(clip=case["clip"], why=why, pause=[man["pause_start"], man["pause_end"]], windows=[])
    for wi, (a, b, text, earlier, made, placed) in enumerate(_windows(case, (man["pause_start"], man["pause_end"]), n_tokens, budget)):
        b = min(b, len(wav) / SR)
        auto = prev_text_before(be, wav, a)
        redecoded = be.transcribe(wav[int(a * SR):int(b * SR)], prev_text=auto).text
        atts = {}
        for key, prev in (("with_earlier_text", earlier), ("without", None)):
            att = explain(be, wav, patch_s=patch, n_bands=bands, batch=batch, transcript=text, prev_text=prev, start=a, end=b)
            atts[key] = (att, token_summary(att))
            if key == "with_earlier_text":
                from ways.figure import LayoutError

                p0, p1 = man["pause_start"] - a, man["pause_end"] - a
                try:
                    clip_figure(att, None, wav[int(a * SR):int(b * SR)], OUT / f"{name}__{case['clip']}__window{wi + 1}.png",
                                title=f"{case['clip']}  ·  {name}  ·  window from {a:g} s, Whisper's own transcript and earlier text",
                                window=(max(p0, 0.0), min(p1, b - a)))
                    figure = f"{name}__{case['clip']}__window{wi + 1}.png"
                except LayoutError as e:
                    figure = f"not drawn: {str(e)[:80]}"
        att = atts["with_earlier_text"][0]
        copied = _copied([w["word"] for w in att.words], earlier)
        assert len(att.words) == len(made), (len(att.words), len(made))
        tok_word = {k: wj for wj, w in enumerate(att.words) for k in w["toks"]}
        toks = []
        for k, (rc, rn) in enumerate(zip(atts["with_earlier_text"][1], atts["without"][1], strict=True)):
            top = rc.get("top_centre_s", float("nan"))
            toks.append(dict(k=k, piece=rc["piece"], word=tok_word[k], made_up=bool(made[tok_word[k]]), copied=bool(copied[tok_word[k]]),
                             placed_in_pause=bool(placed[tok_word[k]][0]), long_form_segment=list(placed[tok_word[k]][1:]),
                             whisper_time_s=rc["t_tok"], surprisal_with=rc["surprisal0"], surprisal_without=rn["surprisal0"],
                             top_s_with=top, top_s_without=rn.get("top_centre_s", float("nan")),
                             top_in_pause=bool(man["pause_start"] <= top < man["pause_end"]), flip_any_with=rc["flip_any"]))
        result["windows"].append(dict(start_s=a, end_s=b, figure=figure, transcript=text, earlier_text=earlier, earlier_text_used=att.prev_text,
                                      n_prompt_tokens=att.n_prompt_tokens, auto_earlier_text=auto, redecoded_with_auto=redecoded,
                                      seconds=sum(x[0].seconds for x in atts.values()), n_forward=sum(x[0].n_forward for x in atts.values()),
                                      tokens=toks))
        print(f"{case['clip']} window {wi + 1}: {a:.2f} to {b:.2f} s, {len(toks)} tokens, {sum(t['placed_in_pause'] for t in toks)} placed in the pause, "
              f"{sum(t['made_up'] for t in toks)} made up, {sum(t['copied'] for t in toks)} copied", flush=True)
    return result


def _word_classes(row, ref, n=4):
    """The class of every word of a long-form hypothesis, by the rule fixed before the word-sources run:
    spoken (not inserted against the reference), copy (inserted and inside a word n-gram the reference
    also holds), and for the other inserted words, by the run of consecutive inserted words they sit
    in: invented (at least four different words, at least half of the run different, no reference
    n-gram in the run, as _invented), loop (at least four words, fewer than half different) or other."""
    words = [normalize_text(w) for s in row["segments"] for w in s["text"].split()]
    made = row["made_up"]
    ref_w = normalize_text(ref).split()
    grams = {" ".join(ref_w[i:i + n]) for i in range(len(ref_w) - n + 1)}
    idx = [i for i, w in enumerate(words) if w]
    copy = [False] * len(words)
    for i in range(len(idx) - n + 1):
        if " ".join(words[j] for j in idx[i:i + n]) in grams:
            for j in idx[i:i + n]:
                copy[j] = True
    out = ["spoken" if not m else "other" for m in made]
    run = []
    for i, (w, m) in enumerate(zip(words + [""], made + [False], strict=True)):
        if m and w:
            run.append(i)
            continue
        if run:
            ws = [words[j] for j in run]
            k = len(set(ws))
            if len(ws) >= 4 and k >= 4 and k >= len(ws) / 2 and not any(" ".join(ws[q:q + n]) in grams for q in range(len(ws) - n + 1)):
                kind = "invented"
            elif len(ws) >= 4 and k < len(ws) / 2:
                kind = "loop"
            else:
                kind = "other"
            for j in run:
                out[j] = kind
        run = []
    return [("copy" if c and m else k) for k, c, m in zip(out, copy, made, strict=True)]


def _lean(w):
    """The source with the largest rise, or none when no source raises the word's surprisal."""
    d = {k: w[f"d_{k}"] for k in ("audio", "prev_text", "own_text") if w[f"d_{k}"] is not None}
    best = max(d, key=d.get)
    return best if d[best] > 0 else "none"


def _replay(be, wav):
    """Long-form decoding as transcribe() runs it, with each window's encoder input recorded. Returns the
    segments and, per window, the encoder input and the full decoder sequence (from the window's own
    generate output, which every segment of the window carries) with the segments cut from it."""
    import torch

    f = be.proc.feature_extractor(wav, sampling_rate=SR, return_tensors="pt", truncation=False, padding="longest", return_attention_mask=True)
    seen = []
    hook = be.model.get_encoder().register_forward_pre_hook(
        lambda mod, args, kw: seen.append((kw.get("input_features", args[0] if args else None)).detach().clone()), with_kwargs=True)
    try:
        with torch.no_grad():
            out = be.model.generate(f.input_features.to(be.device), attention_mask=f.attention_mask.to(be.device), language="en",
                                    task="transcribe", return_timestamps=True, condition_on_prev_tokens=True, return_segments=True)
    finally:
        hook.remove()
    windows, by_result = [], {}
    for si, seg in enumerate(out["segments"][0]):
        r = seg["result"]
        if id(r) not in by_result:
            seq = r["sequences"] if isinstance(r, dict) else r
            by_result[id(r)] = len(windows)
            windows.append(dict(seq=seq.cpu().numpy().astype(np.int64), segments=[]))
        a, b = int(seg["idxs"][0]), int(seg["idxs"][1])
        assert np.array_equal(windows[by_result[id(r)]]["seq"][a:b], seg["tokens"].cpu().numpy()), "segment tokens are not where idxs says"
        windows[by_result[id(r)]]["segments"].append((si, a, b))
    assert len(windows) == len(seen), (len(windows), len(seen))
    for w, x in zip(windows, seen, strict=True):
        w["features"] = x
    segs = [dict(start=float(s["start"]), end=float(s["end"]), text=be.proc.tokenizer.decode(s["tokens"], skip_special_tokens=True).strip())
            for s in out["segments"][0]]
    return segs, windows


def sources(model_id, batch=4):
    """Word sources on what Whisper saw: the long-form windows of the recordings the score step picked."""
    from ways import load_backend
    from ways.provenance import git_dirty
    from ways.sources import word_sources

    dirty = git_dirty()
    name = model_id.split("/")[-1]
    picked = [c["clip"] for c in json.loads((OUT / f"score__{name}.json").read_text())["cases"]]
    saved = {r["clip"]: r for r in json.loads((OUT / f"transcripts__{name}.json").read_text()) if r["condition_on_prev"]}
    man = {r["clip"]: r for r in _manifest()}
    be = load_backend("hf-whisper", model_id, revision=REVISIONS.get(model_id))
    tok = be.proc.tokenizer
    sot = int(be.model.generation_config.decoder_start_token_id)
    silence = be.proc.feature_extractor(np.zeros(int(30 * SR), np.float32), sampling_rate=SR, return_tensors="pt").input_features.to(be.device)
    results = dict(model=name, batch=batch, recordings=[])
    for clip in picked:
        t0 = time.time()
        wav, _ = sf.read(CACHE / f"{clip}.wav", dtype="float32")
        segs, windows = _replay(be, wav)
        same = [s["text"] for s in segs] == [s["text"] for s in saved[clip]["segments"]]
        ref = " ".join(u["text"] for u in man[clip]["utterances"])
        classes = _word_classes(saved[clip], ref)
        seg_words, k = [], 0
        for s in saved[clip]["segments"]:
            seg_words.append(list(range(k, k + len(s["text"].split())))); k += len(s["text"].split())
        rec = dict(clip=clip, replay_matches_saved=same, n_windows=len(windows), windows=[])
        for wi, w in enumerate(windows):
            seq = w["seq"]
            n_prompt = int(np.where(seq == sot)[0][0])
            prompt = seq[:n_prompt]
            tr = be._sequence(prompt, seq[n_prompt:], tok.decode(prompt[1:].tolist(), skip_special_tokens=True).strip() if n_prompt else None, "model")
            ws = word_sources(be, tr, features=w["features"], silence=silence, batch=batch)
            target = tr.keep + 1
            label = [None] * len(ws.words)
            for si, a, b in w["segments"]:
                inside = [j for j, word in enumerate(ws.words) if a <= target[word["toks"][0]] < b]
                if same and len(inside) == len(seg_words[si]):
                    for j, hj in zip(inside, seg_words[si], strict=True):
                        label[j] = classes[hj]
                else:
                    for j in inside:
                        label[j] = "unmatched"
            rows = [dict(word=x["word"], cls=label[j] or "dropped", surprisal=x["surprisal"], d_audio=x["d_audio"], d_prev_text=x["d_prev_text"],
                         d_own_text=x["d_own_text"], lean=_lean(x)) for j, x in enumerate(ws.words)]
            rec["windows"].append(dict(window=wi + 1, n_prompt_tokens=n_prompt, n_decoder_tokens=int(len(seq)),
                                       segments=[[segs[si]["start"], segs[si]["end"]] for si, _, _ in w["segments"]],
                                       n_encoder=ws.n_encoder, n_decoder=ws.n_decoder, words=rows))
        rec["seconds"] = time.time() - t0
        results["recordings"].append(rec)
        n = sum(len(x["words"]) for x in rec["windows"])
        print(f"{clip}: {len(windows)} windows, {n} words, replay matches the saved transcript: {same}, {rec['seconds']:.0f} s", flush=True)
    (OUT / f"sources__{name}.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    _provenance(OUT / f"provenance__{name}__sources.json", dirty, inputs={"manifest": str(OUT / "manifest.json")},
                seeds={"build": SEED}, models={model_id: REVISIONS.get(model_id)},
                extra=dict(step="sources", decoding="greedy long-form, return_timestamps, condition_on_prev_tokens on (replayed)",
                           clips=picked, batch=batch))


def _med(v):
    v = [x for x in v if x == x]
    return float(np.median(v)) if v else float("nan")


def summarise():
    """summary.md and summary.json from the transcripts and the scores of every model run so far."""
    from ways.metrics import normalize_text as nt

    man = {r["clip"]: r for r in _manifest()}
    out, L = dict(transcripts={}, scores={}), ["# Made-up words in long pauses", ""]
    for p in sorted(OUT.glob("transcripts__*.json")):
        name = p.stem.split("__", 1)[1]
        rows = json.loads(p.read_text())
        L += [f"## {name}, long-form transcription of {len(man)} recordings", "",
              "| earlier-text conditioning | mean WER | recordings with made-up words in pause segments | made-up words there | recordings with copied 4-grams | copied 4-grams |",
              "|---|---|---|---|---|---|"]
        out["transcripts"][name] = {}
        for cond in (True, False):
            R = [r for r in rows if r["condition_on_prev"] == cond]
            d = dict(n=len(R), mean_wer=float(np.mean([r["wer"] for r in R])), clips_made_up_pause=sum(r["n_made_up_pause_segments"] > 0 for r in R),
                     made_up_pause=sum(r["n_made_up_pause_segments"] for r in R), clips_copied=sum(r["repeated_4grams"] > 0 for r in R),
                     copied=sum(r["repeated_4grams"] for r in R))
            out["transcripts"][name]["on" if cond else "off"] = d
            L.append(f"| {'on' if cond else 'off'} | {d['mean_wer']:.3f} | {d['clips_made_up_pause']} of {d['n']} | {d['made_up_pause']} | {d['clips_copied']} | {d['copied']} |")
        L += ["", "By pause and fill, conditioning on (off): recordings with made-up words in pause segments.", "",
              "| pause | " + " | ".join(FILLS) + " |", "|---|" + "---|" * len(FILLS)]
        for pause in PAUSES:
            cells = []
            for kind in FILLS:
                c = [sum(r["n_made_up_pause_segments"] > 0 for r in rows if r["condition_on_prev"] == cond and man[r["clip"]]["fill"] == kind
                         and man[r["clip"]]["pause_s"] == pause) for cond in (True, False)]
                cells.append(f"{c[0]} ({c[1]})")
            L.append(f"| {pause:g} s | " + " | ".join(cells) + " |")
        L.append("")
    for p in sorted(OUT.glob("score__*.json")):
        res = json.loads(p.read_text())
        name = res["model"]
        if not res.get("cases"):
            L += [f"## {name}, WAYS", "", res.get("note", "no case"), ""]
            continue
        out["scores"][name] = []
        for case in res["cases"]:
            L += [f"## {name}, WAYS on {case['clip']}, the recording with the {case['why']} (pause {case['pause'][0]:.2f} to {case['pause'][1]:.2f} s, "
                  f"{res['patch_s']:g} s patches, {res['n_bands']} bands)", ""]
            for wi, w in enumerate(case["windows"]):
                T = w["tokens"]
                groups = {"made up": [t for t in T if t["made_up"]], "spoken": [t for t in T if not t["made_up"]]}
                same = nt(w["redecoded_with_auto"]) == nt(w["transcript"])
                L += [f"Window {wi + 1}, {w['start_s']:.2f} to {w['end_s']:.2f} s, {len(T)} tokens ({sum(t['made_up'] for t in T)} made up against "
                      f"the reference), earlier text {w['n_prompt_tokens']} decoder tokens.",
                      f"Re-decoded with `--prev-text-auto`: {'the same words as the long-form run' if same else 'different words from the long-form run'}.", "",
                      "| tokens | n | Whisper placed them in the pause | copied from the earlier text | median surprisal with earlier text | without | "
                      "rise of more than 0.5 nats without | a patch erasure flips the token | top patch in the pause | top patch inside the token's long-form segment |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
                row = dict(start_s=w["start_s"], end_s=w["end_s"], auto_same_words=same, groups={})
                for g, ts in groups.items():
                    if not ts:
                        continue
                    d = dict(n=len(ts), s_with=_med([t["surprisal_with"] for t in ts]), s_without=_med([t["surprisal_without"] for t in ts]),
                             rise=_med([t["surprisal_without"] - t["surprisal_with"] for t in ts]),
                             rise_over_half=float(np.mean([t["surprisal_without"] - t["surprisal_with"] > 0.5 for t in ts])),
                             placed=float(np.mean([t["placed_in_pause"] for t in ts])), copied=float(np.mean([t["copied"] for t in ts])),
                             flips=float(np.mean([t["flip_any_with"] for t in ts])),
                             in_pause=float(np.mean([t["top_in_pause"] for t in ts])),
                             in_segment=float(np.mean([t["long_form_segment"][0] <= t["top_s_with"] <= t["long_form_segment"][1] for t in ts])),
                             dist=_med([abs(t["top_s_with"] - t["whisper_time_s"]) for t in ts]))
                    row["groups"][g] = d
                    L.append(f"| {g} | {d['n']} | {d['placed']:.0%} | {d['copied']:.0%} | {d['s_with']:.2f} | {d['s_without']:.2f} | "
                             f"{d['rise_over_half']:.0%} | {d['flips']:.0%} | {d['in_pause']:.0%} | {d['in_segment']:.0%} |")
                out["scores"][name].append(row)
                L.append("")
    for p in sorted(OUT.glob("sources__*.json")):
        res = json.loads(p.read_text())
        name = res["model"]
        words = [dict(w, clip=r["clip"]) for r in res["recordings"] for win in r["windows"] for w in win["words"]]
        L += [f"## {name}, word sources on the long-form windows as Whisper saw them", "",
              "Every word of every window of the recordings above, replayed: " + ", ".join(
                  f"{r['clip']} ({r['n_windows']} windows, replay {'matches' if r['replay_matches_saved'] else 'does not match'} the saved transcript)"
                  for r in res["recordings"]) + ". The d columns are medians of the rise in surprisal (nats) when the source is taken away. "
              "A word leans on the source with the largest rise.", "",
              "| recording | class | words | median surprisal | d audio | d earlier text | d earlier words | lean audio | lean earlier text | lean earlier words | lean none |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        out["sources"] = {name: {}}
        for clip in [r["clip"] for r in res["recordings"]] + ["all three"]:
            for cls in ("spoken", "invented", "loop", "copy", "other", "dropped", "unmatched"):
                ws = [w for w in words if w["cls"] == cls and clip in (w["clip"], "all three")]
                if not ws:
                    continue
                d = dict(n=len(ws), surprisal=_med([w["surprisal"] for w in ws]), d_audio=_med([w["d_audio"] for w in ws]),
                         d_prev_text=_med([w["d_prev_text"] for w in ws if w["d_prev_text"] is not None]),
                         n_with_prev_text=sum(w["d_prev_text"] is not None for w in ws), d_own_text=_med([w["d_own_text"] for w in ws]),
                         lean={k: float(np.mean([w["lean"] == k for w in ws])) for k in ("audio", "prev_text", "own_text", "none")})
                out["sources"][name].setdefault(clip, {})[cls] = d
                L.append(f"| {clip} | {cls} | {d['n']} | {d['surprisal']:.2f} | {d['d_audio']:.2f} | {d['d_prev_text']:.2f} | {d['d_own_text']:.2f} | "
                         f"{d['lean']['audio']:.0%} | {d['lean']['prev_text']:.0%} | {d['lean']['own_text']:.0%} | {d['lean']['none']:.0%} |")
        L.append("")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(L))


def recount(name):
    """Recompute the counts of a transcribe run from its saved segments (no decoding)."""
    by = {r["clip"]: r for r in _manifest()}
    p = OUT / f"transcripts__{name}.json"
    rows = json.loads(p.read_text())
    for row in rows:
        c, made = _counts(by[row["clip"]], row["segments"])
        row.update(c, made_up=made)
    p.write_text(json.dumps(rows, indent=1) + "\n")
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build()
    elif cmd == "transcribe":
        transcribe(sys.argv[2])
    elif cmd == "recount":
        recount(sys.argv[2])
    elif cmd == "summarise":
        summarise()
    elif cmd == "sources":
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--batch", type=int, default=4)
        a = ap.parse_args(sys.argv[2:])
        sources(a.model, a.batch)
    elif cmd == "score":
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--patch", type=float, default=0.1)
        ap.add_argument("--bands", type=int, default=8); ap.add_argument("--batch", type=int, default=32)
        a = ap.parse_args(sys.argv[2:])
        score(a.model, a.patch, a.bands, a.batch)
    else:
        print(__doc__)
