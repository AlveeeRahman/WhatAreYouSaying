"""Exploratory, dev split only: can features WAYS already computes find invented words better than entropy?

Out-of-fold AUROC for invented against spoken words, five folds grouped by recording, so no recording is in
both the fitting and the scoring folds. Benchmark metadata (fill type, pause length) is never a feature.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COAL = ["none", "A", "B", "C", "AB", "AC", "BC", "ABC"]


def features(d, op="primary"):
    s = {c: d[f"S_{op}_{c}"] for c in COAL}
    f = pd.DataFrame(index=d.index)
    f["surprisal"] = s["ABC"]
    f["entropy"] = d["entropy"]
    f["avg_logprob"] = d["avg_logprob"]
    f["no_speech_prob"] = d["no_speech_prob"]
    f["compression_ratio"] = d["compression_ratio"]
    f["d_A"] = s["BC"] - s["ABC"]
    f["d_B"] = s["AC"] - s["ABC"]
    f["d_C"] = s["AB"] - s["ABC"]
    for c in COAL[:-1]:
        f[f"S_{c}"] = s[c]
    tot = f[["d_A", "d_B", "d_C"]].clip(lower=0).sum(axis=1) + 1e-6
    f["share_A"] = f["d_A"].clip(lower=0) / tot
    f["share_B"] = f["d_B"].clip(lower=0) / tot
    f["has_prompt"] = d["has_prompt"].astype(float)
    f["rel_pos"] = d["word_index"] / d["n_words"].clip(lower=1)
    f["n_tokens"] = d["n_tokens"]
    return f


def oof(model, X, y, g):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        model.fit(X.iloc[tr], y[tr])
        p[te] = model.predict_proba(X.iloc[te])[:, 1]
    return p


def main(model_name):
    d = pd.read_csv(f"paper/results/rq1/dev/scores__whisper-{model_name}.csv.gz")
    d = d[d["cls"].isin(["spoken", "invented"])].reset_index(drop=True)
    y = (d["cls"] == "invented").to_numpy().astype(int)
    g = d["recording"].to_numpy()
    f = features(d)
    print(f"whisper-{model_name} dev: {y.sum()} invented words in {d.loc[y == 1, 'recording'].nunique()} recordings, {len(y) - y.sum()} spoken")
    for col in ["surprisal", "entropy", "d_A", "share_A", "d_B", "share_B"]:
        sign = -1 if col in ("d_A", "share_A") else 1
        print(f"  single {col:>10}: {roc_auc_score(y, sign * f[col]):.3f}")
    base = ["surprisal", "entropy"]
    whisper = base + ["avg_logprob", "no_speech_prob", "compression_ratio"]
    three = whisper + ["d_A", "d_B", "d_C", "share_A", "share_B"]
    full = three + [f"S_{c}" for c in COAL[:-1]] + ["has_prompt", "rel_pos", "n_tokens"]
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    for name, cols in [("LR surprisal+entropy", base), ("LR + Whisper signals", whisper), ("LR + three sources", three), ("LR all", full)]:
        print(f"  {name:>22}: {roc_auc_score(y, oof(lr(), f[cols], y, g)):.3f}")
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=0)
    print(f"  {'GB Whisper signals':>22}: {roc_auc_score(y, oof(gb, f[whisper], y, g)):.3f}")
    print(f"  {'GB all':>22}: {roc_auc_score(y, oof(gb, f[full], y, g)):.3f}")


if __name__ == "__main__":
    for m in sys.argv[1:] or ["large-v3"]:
        main(m)


def within_windows(model_name):
    d = pd.read_csv(f"paper/results/rq1/dev/scores__whisper-{model_name}.csv.gz")
    d = d[d["cls"].isin(["spoken", "invented"])].reset_index(drop=True)
    key = d["recording"].astype(str) + "/" + d["window"].astype(str)
    hit = key.isin(set(key[d["cls"] == "invented"]))
    d = d[hit].reset_index(drop=True)
    y = (d["cls"] == "invented").to_numpy().astype(int)
    g = d["recording"].to_numpy()
    f = features(d)
    print(f"whisper-{model_name} dev, only windows that hold an invented word: {y.sum()} invented, {len(y) - y.sum()} spoken")
    for col in ["surprisal", "entropy", "d_A", "share_A", "share_B", "rel_pos"]:
        sign = -1 if col in ("d_A", "share_A") else 1
        print(f"  single {col:>10}: {roc_auc_score(y, sign * f[col]):.3f}")
    base = ["surprisal", "entropy"]
    three = base + ["d_A", "d_B", "d_C", "share_A", "share_B"]
    full = three + [f"S_{c}" for c in COAL[:-1]] + ["has_prompt", "rel_pos", "n_tokens"]
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    for name, cols in [("LR surprisal+entropy", base), ("LR + three sources", three), ("LR all word-level", full)]:
        print(f"  {name:>22}: {roc_auc_score(y, oof(lr(), f[cols], y, g)):.3f}")
