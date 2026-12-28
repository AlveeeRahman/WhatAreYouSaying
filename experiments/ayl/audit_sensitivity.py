"""Exploratory, not pre-registered: why the audit's two positive controls failed, and what would make it sensitive.

Run after experiments/ayl/audit_trial.py. Adds one channel feature (the share of non-speech energy below 80 Hz)
for the hum control, and varies the words classifier's regularisation for the word control. Results go to
experiments/results/ayl/audit_sensitivity.json, apart from the pre-registered results.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import audit_trial as a

from ayl.measure import speech_regions


def low_band_db(x, regs):
    mask = np.ones(len(x), bool)
    for s, e in regs:
        mask[int(max(0, s - 0.05) * a.SR) : int((e + 0.05) * a.SR)] = False
    g = x[mask].astype(np.float64)
    if len(g) < a.SR // 4:
        return np.nan
    ps = np.abs(np.fft.rfft(g)) ** 2
    f = np.fft.rfftfreq(len(g), 1 / a.SR)
    return float(10 * np.log10(ps[f < 80].sum() / ps.sum() + 1e-12))


def text_oof_c(texts, y, g, c, erase=None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    docs = a._docs(texts, erase)
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(docs, y, g):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"[a-z']+")
        m = LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(v.fit_transform([docs[i] for i in tr]), y[tr])
        p[te] = m.predict_proba(v.transform([docs[i] for i in te]))[:, 1]
    return p


def main():
    t0 = time.time()
    rng = np.random.default_rng(a.SEED)
    clips = a.load()
    y = np.array([c["label"] for c in clips])
    g = np.array([c["group"] for c in clips])
    rows = json.loads((a.ROOT / "features.json").read_text())
    lb, lbh, lbhp = [], [], []
    for c in clips:
        x = a.audio(c["path"])
        regs = speech_regions(x, a.SR)
        hx = a.hum(x, regs, rng) if c["label"] == 1 else x
        lb.append(low_band_db(x, regs))
        lbh.append(low_band_db(hx, regs))
        lbhp.append(low_band_db(a.highpass(hx), regs))
    C = np.array([[r[k] for k in a.CHANNEL] for r in rows], dtype=float)
    Ch = np.array([[r[f"hum_{k}"] for k in a.CHANNEL] for r in rows], dtype=float)
    Chp = np.array([[r[f"humhp_{k}"] for k in a.CHANNEL] for r in rows], dtype=float)
    brng = np.random.default_rng(a.SEED)
    res = dict(note="exploratory, not pre-registered")
    res["channel_plus_lowband"] = a.auroc_ci(y, a.oof(np.column_stack([C, lb]), y, g), g, brng)
    res["hum_channel_plus_lowband"] = a.auroc_ci(y, a.oof(np.column_stack([Ch, lbh]), y, g), g, brng)
    res["hum_after_highpass_plus_lowband"] = a.auroc_ci(y, a.oof(np.column_stack([Chp, lbhp]), y, g), g, brng)
    texts = [c["text"] for c in clips]
    ctl = [t + " indeed" if c["label"] == 1 else t for t, c in zip(texts, clips, strict=True)]
    res["word_control_by_C"] = {}
    for cval in (1.0, 10.0, 100.0):
        res["word_control_by_C"][str(cval)] = dict(
            with_token=a.auroc_ci(y, text_oof_c(ctl, y, g, cval), g, brng),
            token_erased=a.auroc_ci(y, text_oof_c(ctl, y, g, cval, erase={"indeed"}), g, brng),
            no_token=a.auroc_ci(y, text_oof_c(texts, y, g, cval), g, brng),
        )
    (a.OUT / "audit_sensitivity.json").write_text(json.dumps(res, indent=1) + "\n")
    from ways.provenance import manifest, sha256

    (a.OUT / "provenance__audit_sensitivity.json").write_text(json.dumps(manifest(seeds=dict(rng=a.SEED), extra=dict(
        script="experiments/ayl/audit_sensitivity.py", dataset_zip_sha256=sha256(a.ZIP), wall_s=round(time.time() - t0, 1))), indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
