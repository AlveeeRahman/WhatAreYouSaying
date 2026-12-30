"""Score the trained cue model once on LibriSpeech test-clean, as pre-registered in research/ayl/model-prereg.md (H1 and
the cue-model controls of section 5).

Usage: python experiments/ayl/eval_cues.py [--ckpt experiments/results/ayl-cues/best.pt] [--windows 1000]

Writes experiments/results/ayl/cues_test.json and its provenance record. Reported:
  * frame AUROC per cue on test windows made like the training windows, with intervals from resampling windows
  * planted frames against sham-edited frames, per edited cue (the sham check)
  * the same windows high-passed at 4 kHz and low-passed at 60 Hz (an artefact check)
  * fixed-strength curves: one cue per window at set sizes, clean audio
  * real speech: the pitch-up output against frames whose pYIN pitch is 2 semitones or more over the window median
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))

from cues import CUES, FRAME, SR, CueSynth
from train_cues import CueWindows, auc, build, frame_scores, load, predict, speech_index

OUT = HERE.parent / "results/ayl"
SEED = 9101
BOOT = 1000
STRENGTHS = {"pitch_up": [0.5, 1.0, 2.0, 4.0], "rate_slow": [0.95, 0.9, 0.8], "rate_fast": [1.05, 1.1, 1.25],
             "louder": [1.5, 3.0, 6.0], "pause": [0.15, 0.3, 0.6]}


def boot_auc(p, y, ig, j, rng, n=BOOT):
    """Percentile interval of one cue's frame AUROC, resampling whole windows."""
    W = len(p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, W, W)
        m = ~ig[idx, :, j]
        vals.append(auc(p[idx, :, j][m], y[idx, :, j][m]))
    vals = np.array([v for v in vals if v == v])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) else [None, None]


def filtered(X, kind):
    sos = butter(8, 4000, "high", fs=SR, output="sos") if kind == "highpass_4k" else butter(8, 60, "low", fs=SR, output="sos")
    return torch.from_numpy(sosfiltfilt(sos, X.numpy(), axis=-1).astype(np.float32).copy())


def strength_windows(index, cue, value, n, seed, matched=False):
    """n clean windows, each with exactly one planted cue of the given size placed inside the window."""
    cs = CueSynth(matched=matched)
    xs, ys, igs = [], [], []
    rng = np.random.default_rng(seed)
    tries = 0
    while len(xs) < n and tries < 20 * n:
        tries += 1
        path = index[int(rng.integers(len(index)))][0]
        src = load(path)
        if len(src) < cs.n + SR:
            continue
        o = int(rng.integers(0, len(src) - cs.n - SR // 2 + 1))
        x = src[o : o + cs.n + SR // 2].astype(np.float32)
        lab = np.zeros(len(x), np.uint8)
        if cue == "pitch_up":
            x, lab, ev = (cs.pitch_up_matched if matched else cs.pitch_up)(x, lab, rng, st=value)
        elif cue in ("rate_slow", "rate_fast"):
            x, lab, ev = (cs.rate_matched if matched else cs.rate)(x, lab, rng, rt=value)
        elif cue == "louder":
            x, lab, ev = cs.louder(x, lab, rng, db=value)
        else:
            x, lab, ev = cs.insert_pause(x, lab, rng, dur=value)
        if ev is None:
            continue
        mid = (ev.start + ev.end) // 2
        s = int(np.clip(mid - cs.n // 2, 0, len(x) - cs.n))
        x, lab = x[s : s + cs.n], lab[s : s + cs.n]
        if len(x) < cs.n:
            continue
        t, ig, _ = cs.frame_labels(x, lab)
        xs.append(x * (0.5 / (np.abs(x).max() + 1e-9)))
        ys.append(t)
        igs.append(ig)
    return torch.from_numpy(np.stack(xs)), np.stack(ys), np.stack(igs)


def real_pitch(index, n, seed):
    """Unedited windows with frame labels: 1 where pYIN pitch is at least 2 semitones over the window's voiced median,
    0 on other voiced frames, ignored where unvoiced."""
    import librosa

    rng = np.random.default_rng(seed)
    cs = CueSynth()
    xs, ys, igs = [], [], []
    while len(xs) < n:
        src = load(index[int(rng.integers(len(index)))][0])
        if len(src) < cs.n:
            continue
        o = int(rng.integers(0, len(src) - cs.n + 1))
        x = src[o : o + cs.n].astype(np.float32)
        f0, v, _ = librosa.pyin(x, fmin=60, fmax=500, sr=SR, frame_length=1024, hop_length=FRAME)
        f0, v = f0[: cs.nf], v[: cs.nf]
        ok = v & np.isfinite(f0)
        if ok.sum() < 40:
            continue
        st = 12 * np.log2(np.where(ok, f0, 1.0) / np.median(f0[ok]))
        y = np.zeros((cs.nf, len(CUES)), np.float32)
        ig = np.ones((cs.nf, len(CUES)), bool)
        j = CUES.index("pitch_up")
        y[:, j] = (ok & (st >= 2.0)).astype(np.float32)
        ig[:, j] = ~ok
        xs.append(x)
        ys.append(y)
        igs.append(ig)
    return torch.from_numpy(np.stack(xs)), np.stack(ys), np.stack(igs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE.parent / "results/ayl-cues/best.pt"))
    ap.add_argument("--windows", type=int, default=1000)
    ap.add_argument("--per-strength", type=int, default=150)
    ap.add_argument("--real-windows", type=int, default=300)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--name", default="cues_test")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    backbone = ck["meta"].get("backbone")
    ranges = ck["meta"].get("args", {}).get("ranges", "train")
    matched = bool(ck["meta"].get("args", {}).get("matched", False))
    model = build(pretrained=False, backbone=backbone)
    model.load_state_dict(ck["state_dict"])
    model.to(dev).eval()
    test = speech_index("test-clean")
    babble = [r[0] for r in test[:40]]
    ds = CueWindows(test, SEED, a.windows, babble, ranges=ranges, matched=matched)
    X, Y, IG, SH = (torch.stack(t) for t in zip(*[ds[i] for i in range(a.windows)], strict=True))
    Y, IG, SH = Y.numpy(), IG.numpy(), SH.numpy()
    P = predict(model, X, dev)
    rng = np.random.default_rng(SEED)
    res = dict(backbone=backbone, ranges=ranges, matched=matched, checkpoint_step=ck["meta"]["step"], checkpoint_val=ck["meta"]["val"], test_windows=a.windows,
               test_speakers=len({r[1] for r in test}))
    main_sc = frame_scores(P, Y, IG, SH)
    main_sc["auc_ci"] = {c: boot_auc(P, Y, IG, j, rng) for j, c in enumerate(CUES)}
    res["test"] = main_sc
    res["filtered"] = {k: frame_scores(predict(model, filtered(X, k), dev), Y, IG, SH) for k in ("highpass_4k", "lowpass_60")}
    curves = {}
    for cue, vals in STRENGTHS.items():
        j = CUES.index(cue)
        curves[cue] = []
        for k, v in enumerate(vals):
            Xs, Ys, IGs = strength_windows(test, cue, v, a.per_strength, SEED + 100 * (j + 1) + k, matched)
            Ps = predict(model, Xs, dev)
            m = ~IGs[..., j]
            curves[cue].append(dict(value=v, windows=len(Xs), auc=auc(Ps[..., j][m], Ys[..., j][m]),
                                    positive_frames=int(Ys[..., j][m].sum())))
    res["strength_curves"] = curves
    Xr, Yr, IGr = real_pitch(test, a.real_windows, SEED + 7)
    Pr = predict(model, Xr, dev)
    j = CUES.index("pitch_up")
    m = ~IGr[..., j]
    res["real_pitch"] = dict(windows=len(Xr), auc=auc(Pr[..., j][m], Yr[..., j][m]), ci=boot_auc(Pr, Yr, IGr, j, rng),
                             positive_frames=int(Yr[..., j][m].sum()), voiced_frames=int(m.sum()))
    h1 = all(main_sc["auc"][c] >= 0.90 for c in CUES) and all(v >= 0.85 for v in main_sc["auc_vs_sham"].values())
    res["H1_rule_met"] = bool(h1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=1) + "\n")
    from ways.provenance import manifest

    prov = manifest(inputs=dict(checkpoint=a.ckpt), seeds=dict(test=SEED, boot=SEED),
                    extra=dict(script="experiments/ayl/eval_cues.py", args=vars(a), wall_s=round(time.time() - t0, 1)))
    (out / f"provenance__{a.name}.json").write_text(json.dumps(prov, indent=1, default=str) + "\n")
    print(json.dumps(dict(test=main_sc["auc"], sham=main_sc["auc_vs_sham"], lowpass_60=res["filtered"]["lowpass_60"]["auc"],
                          real_pitch=res["real_pitch"]["auc"], H1=h1), indent=1))


if __name__ == "__main__":
    main()
