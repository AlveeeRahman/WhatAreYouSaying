"""Check AYL's measures against audio with known ground truth.

Usage: python experiments/ayl/validate_measures.py dev|test [n]
dev (seed 101) is for choosing settings, test (seed 202) is run once to report. Results go to
experiments/results/ayl/measures__<split>.json with a provenance record.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import synth

from ayl import measure as m

SEEDS = {"dev": 101, "test": 202}
SNRS = [40, 30, 20, 10]
OUT = Path(__file__).resolve().parents[1] / "results/ayl"


def onset_trials(rng, n, sr):
    rows = []
    for k in range(n):
        kind = "speech" if k % 2 == 0 else "vowel"
        f0 = float(rng.uniform(90, 260))
        seg = synth.speech_cut(rng, sr) if kind == "speech" else synth.vowel(f0, float(rng.uniform(0.25, 0.5)), sr, vibrato_cents=20)
        q = 0.5
        lat = float(rng.uniform(0.35, 1.6))
        for snr in SNRS:
            x = synth.place([(q + lat, seg)], 3.2, sr, snr, rng)
            for c in synth.CODECS:
                y = synth.codec(x, sr, c)
                a = m.measure_answer(y, sr, question_time=q)
                rows.append(dict(kind=kind, snr=snr, codec=c, true_latency=lat, true_duration=len(seg) / sr, f0_true=f0 if kind == "vowel" else None,
                                 latency=None if a is None else a.latency, duration=None if a is None else a.duration,
                                 f0=None if a is None else a.f0_hz))
    return rows


def filled_pause_trials(rng, n, sr):
    rows = []
    for k in range(n):
        seg = synth.speech_cut(rng, sr)
        has = k % 2 == 0
        parts = [(1.4, seg)]
        if has:
            parts.append((0.6, synth.vowel(float(rng.uniform(90, 200)), 0.35, sr, formants=((600, 90), (1100, 100), (2500, 140)))))
        x = synth.place(parts, 3.0, sr, 30, rng)
        a = m.measure_answer(x, sr, question_time=0.3)
        rows.append(dict(has_filler=has, candidates=None if a is None else a.filled_pause_candidates))
    return rows


def summarise(rows, fp_rows):
    out = {}
    for snr in SNRS:
        for c in synth.CODECS:
            g = [r for r in rows if r["snr"] == snr and r["codec"] == c]
            det = [r for r in g if r["latency"] is not None]
            err = np.array([r["latency"] - r["true_latency"] for r in det]) * 1000
            derr = np.array([r["duration"] - r["true_duration"] for r in det]) * 1000
            v = [r for r in det if r["kind"] == "vowel" and r["f0"] == r["f0"]]
            cents = np.array([1200 * np.log2(r["f0"] / r["f0_true"]) for r in v]) if v else np.array([])
            out[f"snr{snr}_{c}"] = dict(
                n=len(g), detected=len(det),
                onset_bias_ms=float(np.median(err)) if len(err) else None,
                onset_abs_median_ms=float(np.median(np.abs(err))) if len(err) else None,
                onset_abs_p95_ms=float(np.percentile(np.abs(err), 95)) if len(err) else None,
                onset_spread_abs_median_ms=float(np.median(np.abs(err - np.median(err)))) if len(err) else None,
                onset_spread_abs_p95_ms=float(np.percentile(np.abs(err - np.median(err)), 95)) if len(err) else None,
                duration_abs_median_ms=float(np.median(np.abs(derr))) if len(derr) else None,
                f0_abs_median_cents=float(np.median(np.abs(cents))) if len(cents) else None,
                f0_abs_p95_cents=float(np.percentile(np.abs(cents), 95)) if len(cents) else None,
            )
    tp = sum(1 for r in fp_rows if r["has_filler"] and (r["candidates"] or 0) >= 1)
    fpos = sum(1 for r in fp_rows if not r["has_filler"] and (r["candidates"] or 0) >= 1)
    pos = sum(1 for r in fp_rows if r["has_filler"])
    out["filled_pause"] = dict(with_filler=pos, found=tp, without_filler=len(fp_rows) - pos, false_alarms=fpos)
    return out


def main():
    split = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    sr = 16000
    rng = np.random.default_rng(SEEDS[split])
    t0 = time.time()
    rows = onset_trials(rng, n, sr)
    fp_rows = filled_pause_trials(rng, n, sr)
    res = dict(split=split, seed=SEEDS[split], n_items=n, sample_rate=sr, snr_db=SNRS, codecs=list(synth.CODECS), summary=summarise(rows, fp_rows))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"measures__{split}.json").write_text(json.dumps(res, indent=1) + "\n")
    import importlib.metadata

    from ways.provenance import manifest

    prov = manifest(seeds=dict(rng=SEEDS[split]), extra=dict(script="experiments/ayl/validate_measures.py", split=split, n_items=n,
                    silero_vad=importlib.metadata.version("silero-vad"), wall_s=round(time.time() - t0, 1)))
    (OUT / f"provenance__measures__{split}.json").write_text(json.dumps(prov, indent=1, default=str) + "\n")
    for k, v in res["summary"].items():
        print(k, v)


if __name__ == "__main__":
    main()
