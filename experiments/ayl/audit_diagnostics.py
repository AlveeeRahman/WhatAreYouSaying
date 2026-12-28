"""Exploratory, not pre-registered: per-fold AUROC and the hum's effect on the noise floor, to explain the failed controls.

Results go to experiments/results/ayl/audit_diagnostics.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import audit_trial as a


def main():
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    clips = a.load()
    y = np.array([c["label"] for c in clips])
    g = np.array([c["group"] for c in clips])
    texts = [c["text"] for c in clips]
    ctl = [t + " indeed" if c["label"] == 1 else t for t, c in zip(texts, clips, strict=True)]
    rows = json.loads((a.ROOT / "features.json").read_text())
    C = np.array([[r[k] for k in a.CHANNEL] for r in rows], float)
    Ch = np.array([[r[f"hum_{k}"] for k in a.CHANNEL] for r in rows], float)
    folds = list(GroupKFold(n_splits=5).split(texts, y, g))
    out = dict(note="exploratory, not pre-registered", fold_labels=[[int(v) for v in np.bincount(y[te], minlength=2)] for _, te in folds])
    for name, p in (("word_control", a.text_oof(ctl, y, g)), ("words", a.text_oof(texts, y, g)), ("hum_control", a.oof(Ch, y, g)), ("channel", a.oof(C, y, g))):
        per = [float(roc_auc_score(y[te], p[te])) for _, te in folds]
        out[name] = dict(pooled=float(roc_auc_score(y, p)), per_fold=per, per_fold_mean=float(np.mean(per)))
    rise = [r["hum_noise_floor"] - r["noise_floor"] for r, c in zip(rows, clips, strict=True) if c["label"] == 1]
    out["hum_noise_floor_rise_db_median"] = float(np.nanmedian(rise))
    (a.OUT / "audit_diagnostics.json").write_text(json.dumps(out, indent=1) + "\n")
    from ways.provenance import manifest, sha256

    (a.OUT / "provenance__audit_diagnostics.json").write_text(json.dumps(manifest(extra=dict(script="experiments/ayl/audit_diagnostics.py",
        dataset_zip_sha256=sha256(a.ZIP))), indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
