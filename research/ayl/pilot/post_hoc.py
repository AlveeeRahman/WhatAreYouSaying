"""Post-hoc checks on the pilot's saved scores, added after the first run and labelled post hoc.

Two checks the pre-registered plan did not include: the paired difference of each score against the
entropy baseline (the strongest baseline in the run), and the answer length alone as an answer-level
score, which would explain a mean-over-tokens result if hallucinated answers were simply longer.
Reads research/ayl/pilot/results/tokens.npz and writes post_hoc.json next to it. CPU only.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

SEED = 8001
N_BOOT = 2000
SCORES = ["nll", "entropy", "nll_noctx", "neg_dctx", "neg_drep", "csr", "neg_dq"]


def main():
    res = Path(__file__).resolve().parent / "results"
    z = np.load(res / "tokens.npz")
    cut = np.cumsum(z["lengths"])[:-1]
    y = np.split(z["y"], cut)
    s = {k: np.split(z[k], cut) for k in SCORES}
    ya = np.array([t.any() for t in y])
    n = len(y)
    length = np.array([len(t) for t in y], float)
    rng = np.random.default_rng(SEED)
    boots = rng.integers(0, n, size=(N_BOOT, n))

    def tok(k, idx):
        return roc_auc_score(np.concatenate([y[i] for i in idx]), np.concatenate([s[k][i] for i in idx]))

    def ans(k, idx):
        v = length[idx] if k == "length" else np.array([s[k][i].mean() for i in idx])
        return roc_auc_score(ya[idx], v)

    here = Path(__file__).resolve().parent
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=here).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True, cwd=here).strip())
    out = dict(post_hoc=True, pilot=True, commit=commit, code_dirty=dirty, answer_length_auroc=float(roc_auc_score(ya, length)), versus_entropy={})
    for k in ["neg_dctx", "neg_drep", "csr"]:
        row = {}
        for level, f in (("token", tok), ("answer_mean", ans)):
            d = np.array([f(k, b) - f("entropy", b) for b in boots])
            row[level] = dict(minus_entropy=float(f(k, np.arange(n)) - f("entropy", np.arange(n))), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
        out["versus_entropy"][k] = row
    d = np.array([ans("neg_dctx", b) - ans("length", b) for b in boots])
    v = float(ans("neg_dctx", np.arange(n)) - ans("length", np.arange(n)))
    out["neg_dctx_answer_mean_minus_length"] = dict(value=v, ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    hal_len, clean_len = length[ya].mean(), length[~ya].mean()
    out["mean_answer_tokens"] = dict(hallucinated=float(hal_len), clean=float(clean_len))
    (res / "post_hoc.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
