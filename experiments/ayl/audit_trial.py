"""The audit pre-registered in research/ayl/audit-prereg.md: what deception classifiers rely on in the Real-life Trial set.

Usage: python experiments/ayl/audit_trial.py
Reads the set from experiments/cache/ayl-trial (ignored, never committed). Case names are hashed on reading and
never printed or stored. Only aggregate numbers go to experiments/results/ayl/audit.json.
"""

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ayl.measure import energy_db, semitones, speech_regions

ROOT = Path(__file__).resolve().parents[1] / "cache/ayl-trial"
DATA = ROOT / "Real-life_Deception_Detection_2016"
ZIP = ROOT / "RealLifeDeceptionDetection.2016.zip"
OUT = Path(__file__).resolve().parents[1] / "results/ayl"
SR = 16000
SEED = 505
BOOT = 2000
FILLERS = {"um", "uh", "ah", "er", "ellipsismark"}
VOICE_GROUPS = {"pitch": ["f0_median", "f0_spread"], "timing": ["speech_fraction", "pause_rate", "pause_mean"], "loudness": ["loud_spread"], "fillers": ["fp_share"]}
CHANNEL = ["noise_floor", "spec_slope", "rolloff", "gap_level"]


def groups():
    t = (DATA / "README.txt").read_text(errors="replace")
    out = {}
    for clip, role in re.findall(r"\|\s*(trial_(?:lie|truth)_\d+)\.mp4\s*\|\s*([^|]+?)\s*\|", t):
        out[clip] = hashlib.sha256(role.split("/", 1)[-1].strip().lower().encode()).hexdigest()[:12]
    return out


def audio(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def voice_features(x, regs):
    import librosa

    n = len(x) / SR
    sp = sum(e - s for s, e in regs)
    gaps = [regs[i + 1][0] - regs[i][1] for i in range(len(regs) - 1)]
    voiced = np.concatenate([x[int(s * SR) : int(e * SR)] for s, e in regs]) if regs else np.zeros(0, np.float32)
    f0s, fp = [], 0
    if len(voiced) > SR // 2:
        f0, v, _ = librosa.pyin(voiced, fmin=60, fmax=500, sr=SR, frame_length=1024, hop_length=160)
        f0s = f0[v & np.isfinite(f0)]
    for s, e in regs:
        if e - s >= 0.15 and e - s <= 0.8:
            a = x[int(s * SR) : int(e * SR)]
            f0, v, _ = librosa.pyin(a, fmin=60, fmax=500, sr=SR, frame_length=1024, hop_length=160)
            f = f0[v & np.isfinite(f0)]
            if len(f) > 5 and np.std(semitones(f)) < 1.0:
                fp += 1
    _, e = energy_db(voiced, SR, win_s=0.1, hop_s=0.05) if len(voiced) else (None, np.zeros(0))
    return dict(
        f0_median=float(np.median(semitones(f0s))) if len(f0s) else np.nan,
        f0_spread=float(np.std(semitones(f0s))) if len(f0s) else np.nan,
        speech_fraction=sp / n if n else np.nan,
        pause_rate=len(gaps) / sp * 60 if sp else np.nan,
        pause_mean=float(np.mean(gaps)) if gaps else np.nan,
        loud_spread=float(np.std(e)) if len(e) else np.nan,
        fp_share=fp / len(regs) if regs else np.nan,
    )


def channel_features(x, regs):
    mask = np.ones(len(x), bool)
    for s, e in regs:
        mask[int(max(0, s - 0.05) * SR) : int((e + 0.05) * SR)] = False
    g = x[mask]
    if len(g) < SR // 4:
        return dict.fromkeys(CHANNEL, np.nan)
    _, e = energy_db(g, SR, win_s=0.05, hop_s=0.025)
    spec = np.abs(np.fft.rfft(g[: (len(g) // 1024) * 1024].reshape(-1, 1024) * np.hanning(1024), axis=1)) ** 2
    ps = spec.mean(axis=0) + 1e-12
    f = np.fft.rfftfreq(1024, 1 / SR)
    k = (f > 50) & (f < 7000)
    slope = float(np.polyfit(np.log(f[k]), 10 * np.log10(ps[k]), 1)[0])
    c = np.cumsum(ps)
    roll = float(f[np.searchsorted(c, 0.85 * c[-1])])
    return dict(noise_floor=float(np.percentile(e, 20)), spec_slope=slope, rolloff=roll, gap_level=float(np.median(e)))


def highpass(x, hz=80.0):
    return sosfiltfilt(butter(4, hz, btype="highpass", fs=SR, output="sos"), x).astype(np.float32)


def hum(x, regs, rng):
    sp = np.concatenate([x[int(s * SR) : int(e * SR)] for s, e in regs]) if regs else x
    lev = np.sqrt(np.mean(sp.astype(np.float64) ** 2)) * 10 ** (-30 / 20)
    t = np.arange(len(x)) / SR
    return (x + lev * np.sqrt(2) * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 2 * np.pi))).astype(np.float32)


def load():
    gmap = groups()
    clips = []
    for lab, sub in ((1, "Deceptive"), (0, "Truthful")):
        for p in sorted((DATA / "Clips" / sub).glob("*.mp4")):
            tr = DATA / "Transcription" / sub / (p.stem + ".txt")
            clips.append(dict(clip=p.stem, label=lab, group=gmap.get(p.stem, p.stem), path=p, text=tr.read_text(errors="replace") if tr.exists() else ""))
    return clips


def features(clips, rng):
    rows = []
    for k, c in enumerate(clips):
        x = audio(c["path"])
        regs = speech_regions(x, SR)
        r = dict(**voice_features(x, regs), **channel_features(x, regs))
        hx = hum(x, regs, rng) if c["label"] == 1 else x
        r.update({f"hum_{a}": b for a, b in channel_features(hx, regs).items()})
        r.update({f"humhp_{a}": b for a, b in channel_features(highpass(hx), regs).items()})
        r.update({f"hp_{a}": b for a, b in channel_features(highpass(x), regs).items()})
        rows.append(r)
        print(f"{k + 1}/{len(clips)}", flush=True, file=sys.stderr)
    return rows


def oof(X, y, g, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        Xtr, Xte = X[tr].copy(), X[te].copy()
        mu = np.nanmean(Xtr, axis=0)
        Xtr = np.where(np.isfinite(Xtr), Xtr, mu)
        Xte = np.where(np.isfinite(Xte), Xte, mu)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
        m.fit(Xtr, y[tr])
        p[te] = m.predict_proba(Xte)[:, 1]
    return p


def oof_erased(X, y, g, cols):
    """Out-of-fold scores with the given columns replaced by their training-fold mean in the scored fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        mu = np.nanmean(X[tr], axis=0)
        Xtr = np.where(np.isfinite(X[tr]), X[tr], mu)
        Xte = np.where(np.isfinite(X[te]), X[te], mu)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)).fit(Xtr, y[tr])
        Xte = Xte.copy()
        Xte[:, cols] = mu[cols]
        p[te] = m.predict_proba(Xte)[:, 1]
    return p


def _docs(texts, erase):
    out = []
    for s in texts:
        s = s.lower().replace("...", " ellipsismark ")
        out.append(" ".join(w for w in re.findall(r"[a-z']+", s) if not (erase and w in erase)))
    return out


def text_oof(texts, y, g, erase=None, dense=None):
    """Out-of-fold scores from TF-IDF of unigrams and bigrams, with dense voice features beside them when given."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    docs = _docs(texts, erase)
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(docs, y, g):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"[a-z']+")
        A = v.fit_transform([docs[i] for i in tr])
        B = v.transform([docs[i] for i in te])
        if dense is not None:
            mu = np.nanmean(dense[tr], axis=0)
            sc = StandardScaler().fit(np.where(np.isfinite(dense[tr]), dense[tr], mu))
            A = hstack([A, csr_matrix(sc.transform(np.where(np.isfinite(dense[tr]), dense[tr], mu)))]).tocsr()
            B = hstack([B, csr_matrix(sc.transform(np.where(np.isfinite(dense[te]), dense[te], mu)))]).tocsr()
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(A, y[tr])
        p[te] = m.predict_proba(B)[:, 1]
    return p


def auroc_ci(y, p, g, rng):
    from sklearn.metrics import roc_auc_score

    a = float(roc_auc_score(y, p))
    ug = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in ug}
    bs = []
    for _ in range(BOOT):
        s = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        if len(np.unique(y[s])) == 2:
            bs.append(roc_auc_score(y[s], p[s]))
    return dict(auroc=a, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def drop_ci(y, p0, p1, g, rng):
    from sklearn.metrics import roc_auc_score

    ug = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in ug}
    bs = []
    for _ in range(BOOT):
        s = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        if len(np.unique(y[s])) == 2:
            bs.append(roc_auc_score(y[s], p0[s]) - roc_auc_score(y[s], p1[s]))
    return dict(drop=float(roc_auc_score(y, p0) - roc_auc_score(y, p1)), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    clips = load()
    cache = ROOT / "features.json"
    if cache.exists():
        rows = json.loads(cache.read_text())
    else:
        rows = features(clips, rng)
        cache.write_text(json.dumps(rows))
    y = np.array([c["label"] for c in clips])
    g = np.array([c["group"] for c in clips])
    voice_cols = [c for grp in VOICE_GROUPS.values() for c in grp]
    V = np.array([[r[c] for c in voice_cols] for r in rows], dtype=float)
    C = np.array([[r[c] for c in CHANNEL] for r in rows], dtype=float)
    texts = [c["text"] for c in clips]
    res = dict(clips=len(clips), deceptive=int(y.sum()), truthful=int((1 - y).sum()), case_groups=int(len(np.unique(g))))
    pv = oof(V, y, g)
    pt = text_oof(texts, y, g)
    pf = text_oof(texts, y, g, dense=V)
    pc = oof(C, y, g)
    brng = np.random.default_rng(SEED)
    res["q1_voice"] = auroc_ci(y, pv, g, brng)
    res["q1_words"] = auroc_ci(y, pt, g, brng)
    res["q1_fused"] = auroc_ci(y, pf, g, brng)
    res["q2_voice_erasure"] = {}
    for name, cols in VOICE_GROUPS.items():
        ix = [voice_cols.index(c) for c in cols]
        res["q2_voice_erasure"][name] = drop_ci(y, pv, oof_erased(V, y, g, ix), g, brng)
    pt_nf = text_oof(texts, y, g, erase=FILLERS)
    res["q3_words_without_fillers"] = dict(**auroc_ci(y, pt_nf, g, brng), drop=drop_ci(y, pt, pt_nf, g, brng))
    res["q4_channel"] = auroc_ci(y, pc, g, brng)
    Ch = np.array([[r[f"hum_{c}"] for c in CHANNEL] for r in rows], dtype=float)
    Chp = np.array([[r[f"humhp_{c}"] for c in CHANNEL] for r in rows], dtype=float)
    Chp0 = np.array([[r[f"hp_{c}"] for c in CHANNEL] for r in rows], dtype=float)
    a_h = auroc_ci(y, oof(Ch, y, g), g, brng)
    a_hhp = auroc_ci(y, oof(Chp, y, g), g, brng)
    a_hp0 = auroc_ci(y, oof(Chp0, y, g), g, brng)
    texts_ctl = [t + " indeed" if c["label"] == 1 else t for t, c in zip(texts, clips, strict=True)]
    a_w = auroc_ci(y, text_oof(texts_ctl, y, g), g, brng)
    a_w_er = auroc_ci(y, text_oof(texts_ctl, y, g, erase={"indeed"}), g, brng)
    a_w0 = auroc_ci(y, text_oof(texts, y, g, erase={"indeed"}), g, brng)
    res["q5_controls"] = dict(
        hum=dict(channel_with_hum=a_h, after_highpass=a_hhp, highpass_without_hum=a_hp0,
                 passed=bool(a_h["auroc"] > 0.9 and abs(a_hhp["auroc"] - a_hp0["auroc"]) <= 0.05)),
        word=dict(words_with_token=a_w, token_erased=a_w_er, erased_without_token=a_w0,
                  passed=bool(a_w["auroc"] > 0.9 and abs(a_w_er["auroc"] - a_w0["auroc"]) <= 0.05)),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(res, indent=1) + "\n")
    import importlib.metadata

    from ways.provenance import manifest, sha256

    prov = manifest(seeds=dict(bootstrap=SEED), extra=dict(script="experiments/ayl/audit_trial.py", prereg="research/ayl/audit-prereg.md",
                    dataset_zip_sha256=sha256(ZIP), silero_vad=importlib.metadata.version("silero-vad"),
                    scikit_learn=importlib.metadata.version("scikit-learn"), wall_s=round(time.time() - t0, 1)))
    (OUT / "provenance__audit.json").write_text(json.dumps(prov, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
