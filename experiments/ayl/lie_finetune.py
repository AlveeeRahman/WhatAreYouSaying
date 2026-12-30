"""The fine-tuned voice lie model and the nested choice of the final model, as amended on 2026-12-30 in
research/ayl/model-prereg.md (Departures, items 2 to 4, hypothesis H6).

Usage:
  python experiments/ayl/lie_finetune.py features         frozen cue-large features for the logistic candidate
  python experiments/ayl/lie_finetune.py nested           the H6 procedure: inner choice, outer scores, all candidates
  python experiments/ayl/lie_finetune.py final            the chosen candidate refitted on all 121 clips
  add --tiny for a short check of the code path (few steps, one seed, two folds). Its numbers are not results.

Voice only: every candidate sees the clip's audio and nothing else. Case names are hashed when read. Per-fold
scores are cached in experiments/cache/ayl-trial/finetune/ so a crash resumes where it stopped. Trained weights stay
in that ignored cache.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))

from audit_trial import audio, load
from cues import FRAME, SR
from lie_study import FOLD_SEED, ROOT, auroc, encode, summarise, windows

OUT = HERE.parent / "results/ayl"
CACHE = ROOT / "finetune"
CKPT = {"small": HERE.parent / "results/ayl-cues/best.pt", "large": HERE.parent / "results/ayl-cues-large/best.pt"}
CANDIDATES = ["frozen_small", "frozen_large", "lora_small", "lora_large"]
INNER_SEED, SEEDS = 21, (1, 2, 3)
WIN = 8 * SR
STEPS, BS, LR, WD, WARM = 1500, 16, 2e-4, 0.05, 100


class LoRA(nn.Module):
    """y = W x + (B A x) * scale, with W frozen, A small random and B zero at the start."""

    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.a.t() @ self.b.t()) * self.scale


class LieModel(nn.Module):
    """The cue model's encoder with adapters, its layer weighting (trainable), attentive statistics pooling and one
    logit per window."""

    def __init__(self, cue):
        super().__init__()
        self.frontend, self.encoder = cue.frontend, cue.encoder
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        for layer in self.encoder.layers:
            layer.self_attn.q_proj = LoRA(layer.self_attn.q_proj)
            layer.self_attn.v_proj = LoRA(layer.self_attn.v_proj)
        self.layer_w = nn.Parameter(cue.layer_w.detach().clone())
        d = cue.norm.normalized_shape[0]
        self.norm = nn.LayerNorm(d)
        self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))
        self.out = nn.Linear(2 * d, 1)

    def forward(self, wav, valid):
        hs = self.encoder(self.frontend(wav), output_hidden_states=True).hidden_states
        w = torch.softmax(self.layer_w, 0)
        h = self.norm(sum(w[i] * hs[i] for i in range(len(hs))).float())
        T = h.shape[1]
        mask = torch.arange(T, device=h.device)[None] < valid[:, None]
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4)
        a = torch.softmax(a, 1).unsqueeze(-1)
        mu = (a * h).sum(1)
        sd = ((a * (h - mu[:, None]) ** 2).sum(1) + 1e-5).sqrt()
        return self.out(torch.cat([mu, sd], -1)).squeeze(-1)


def load_cue(size, dev):
    from train_cues import build

    ck = torch.load(CKPT[size], map_location="cpu", weights_only=False)
    m = build(pretrained=False, backbone=ck["meta"]["backbone"])
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval()


def nuisance_synth(seed):
    import soundfile as sf
    from aadd.v3.synth import Assets, Synthesizer
    from train_cues import speech_index
    from train_detectors import synth_rirs

    rng = np.random.default_rng(seed)
    babble = [sf.read(r[0], dtype="float32")[0] for r in speech_index("dev-clean")[:40]]
    return Synthesizer(Assets(noises=[], music=[], rirs=synth_rirs(rng), babble=babble), seconds=8.0,
                       class_weights={"pitch_shift": 0.0, "time_stretch": 0.0})


def batch(xs, y, g, idx, rng, syn, bs=BS):
    """BS windows: a class, then a case with clips of that class, then one of its clips, then a random 8 s crop."""
    by = {}
    for i in idx:
        by.setdefault(int(y[i]), {}).setdefault(g[i], []).append(i)
    W, V, L = [], [], []
    for _ in range(bs):
        c = int(rng.integers(2)) if len(by) == 2 else next(iter(by))
        cases = sorted(by[c])
        clips = by[c][cases[int(rng.integers(len(cases)))]]
        x = xs[clips[int(rng.integers(len(clips)))]]
        if len(x) > WIN:
            o = int(rng.integers(0, len(x) - WIN + 1))
            w, v = x[o : o + WIN], WIN // FRAME
        else:
            w, v = np.pad(x, (0, WIN - len(x))), len(x) // FRAME
        w = w * (float(rng.uniform(0.2, 0.9)) / (np.abs(w).max() + 1e-9))
        if syn is not None and rng.random() < 0.5:
            evs = [e for e in syn.sample_events(rng) if e.cls not in ("pitch_shift", "time_stretch")]
            if evs:
                w, _, _, _ = syn.make(w.astype(np.float32), rng, events=evs)
        W.append(w.astype(np.float32))
        V.append(v)
        L.append(c)
    return torch.from_numpy(np.stack(W)), torch.tensor(V), torch.tensor(L, dtype=torch.float32)


@torch.no_grad()
def score(model, xs, idx, dev):
    model.eval()
    out = []
    for i in idx:
        W, valid, _ = windows(xs[i])
        logits = []
        for k in range(0, len(W), 8):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits.append(model(torch.from_numpy(W[k : k + 8]).to(dev), torch.tensor(valid[k : k + 8], device=dev)).float().cpu())
        out.append(float(torch.cat(logits).mean()))
    model.train()
    return np.array(out)


def fit_lora(size, xs, y, g, tr, te, seed, dev, steps, syn, bs=BS, keep=None):
    torch.manual_seed(seed)
    model = LieModel(load_cue(size, dev)).to(dev)
    if size == "large":
        model.encoder.gradient_checkpointing_enable()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    rng = np.random.default_rng([seed, int(te[0])])
    model.train()
    for step in range(1, steps + 1):
        f = step / WARM if step < WARM else 0.5 * (1 + math.cos(math.pi * (step - WARM) / max(1, steps - WARM)))
        for gr in opt.param_groups:
            gr["lr"] = LR * f
        x, v, lab = batch(xs, y, g, tr, rng, syn, bs)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss = F.binary_cross_entropy_with_logits(model(x.to(dev), v.to(dev)).float(), lab.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    s = score(model, xs, te, dev)
    if keep is not None:
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, keep)
    del model, opt
    torch.cuda.empty_cache()
    return s


def frozen_scores(X, y, g, tr, te):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    m.fit(X[tr], y[tr])
    return m.predict_proba(X[te])[:, 1]


def run_candidate(name, ctx, tr, te, seeds, key):
    path = CACHE / f"{key}__{name}.json"
    if path.exists():
        return np.array(json.loads(path.read_text()))
    if name.startswith("frozen"):
        s = frozen_scores(ctx["frozen"][name.split("_")[1]], ctx["y"], ctx["g"], tr, te)
    else:
        size = name.split("_")[1]
        s = np.mean([fit_lora(size, ctx["xs"], ctx["y"], ctx["g"], tr, te, sd, ctx["dev"], ctx["steps"], ctx["syn"], ctx["bs"]) for sd in seeds], 0)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([float(v) for v in s]))
    return s


def context(tiny):
    """In tiny mode the labels are shuffled, 40 clips are used, both sizes load the tiny cue checkpoint and the frozen
    features are random, so a code check never scores the real labels."""
    clips = load()
    y = np.array([c["label"] for c in clips])
    g = np.array([c["group"] for c in clips])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if tiny:
        keep = np.random.default_rng(0).permutation(len(clips))[:40]
        clips, g = [clips[i] for i in keep], g[keep]
        y = np.random.default_rng(1).permutation(y[keep])
        CKPT["small"] = CKPT["large"] = HERE.parent / "results/ayl-cues-tiny/best.pt"
        frozen = {k: np.random.default_rng(2).standard_normal((len(clips), 16)) for k in ("small", "large")}
    else:
        frozen = {"small": np.load(ROOT / "lie_features__orig.npz")["cue"], "large": np.load(ROOT / "lie_features_large__orig.npz")["cue"]}
    xs = [audio(c["path"]) for c in clips]
    return dict(clips=clips, y=y, g=g, dev=dev, frozen=frozen, xs=xs, steps=3 if tiny else STEPS, bs=2 if tiny else BS,
                syn=nuisance_synth(707))


def features():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = ROOT / "lie_features_large__orig.npz"
    if path.exists():
        print("cached")
        return
    m = load_cue("large", dev)
    F_ = [encode(m, audio(c["path"]), dev)[0] for c in load()]
    np.savez(path, cue=np.stack(F_))


def nested(tiny=False):
    from sklearn.model_selection import StratifiedGroupKFold

    t0 = time.time()
    ctx = context(tiny)
    y, g = ctx["y"], ctx["g"]
    cands = CANDIDATES
    outer = list(StratifiedGroupKFold(n_splits=2 if tiny else 5, shuffle=True, random_state=FOLD_SEED).split(y, y, g))
    seeds = SEEDS[:1] if tiny else SEEDS
    final = np.zeros(len(y))
    plain = {c: np.zeros(len(y)) for c in cands}
    chosen, inner_auc = [], []
    for k, (tr, te) in enumerate(outer):
        inner = list(StratifiedGroupKFold(n_splits=2 if tiny else 4, shuffle=True, random_state=INNER_SEED).split(tr, y[tr], g[tr]))
        ia = {}
        for c in cands:
            s = np.zeros(len(tr))
            for j, (itr, ite) in enumerate(inner):
                s[ite] = run_candidate(c, ctx, tr[itr], tr[ite], seeds[:1], f"{'tiny_' if tiny else ''}o{k}_i{j}")
            ia[c] = auroc(y[tr], s)
        best = max(cands, key=lambda c: ia[c])
        chosen.append(best)
        inner_auc.append(ia)
        for c in cands:
            plain[c][te] = run_candidate(c, ctx, tr, te, seeds, f"{'tiny_' if tiny else ''}o{k}")
        final[te] = plain[best][te]
        print(f"outer fold {k}: inner AUROC " + " ".join(f"{c} {v:.3f}" for c, v in ia.items()) + f", chose {best}", flush=True)
    rng = np.random.default_rng(505)
    res = dict(tiny=tiny, folds=len(outer), chosen=chosen, inner_auroc=inner_auc,
               H6_nested=summarise(y, final, g, rng),
               exploratory_plain_oof={c: summarise(y, plain[c], g, rng) for c in cands})
    res["H6_passed"] = bool(res["H6_nested"]["lower_one_sided_95"] > 0.5)
    name = "lie_finetune_tiny.json" if tiny else "lie_finetune.json"
    out = ROOT if tiny else OUT
    (out / name).write_text(json.dumps(res, indent=1) + "\n")
    from ways.provenance import manifest

    prov = manifest(seeds=dict(outer=FOLD_SEED, inner=INNER_SEED, lora=list(seeds), boot=505),
                    extra=dict(script="experiments/ayl/lie_finetune.py nested", tiny=tiny, steps=ctx["steps"], wall_s=round(time.time() - t0, 1)))
    (out / f"provenance__{name}").write_text(json.dumps(prov, indent=1, default=str) + "\n")
    print(json.dumps(dict(chosen=chosen, H6=res["H6_nested"]), indent=1))


def final_model():
    """Refit the most often chosen candidate on all clips and keep it in the ignored cache."""
    res = json.loads((OUT / "lie_finetune.json").read_text())
    best = max(set(res["chosen"]), key=res["chosen"].count)
    ctx = context(False)
    idx = np.arange(len(ctx["y"]))
    if best.startswith("frozen"):
        import pickle

        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
        m.fit(ctx["frozen"][best.split("_")[1]], ctx["y"])
        (CACHE / "final_model.pkl").write_bytes(pickle.dumps(dict(candidate=best, model=m)))
    else:
        size = best.split("_")[1]
        files = []
        for sd in SEEDS:
            f = CACHE / f"final_lora_{size}_seed{sd}.pt"
            fit_lora(size, ctx["xs"], ctx["y"], ctx["g"], idx, idx[:1], sd, ctx["dev"], ctx["steps"], ctx["syn"], keep=f)
            files.append(f.name)
        (CACHE / "final_model.json").write_text(json.dumps(dict(candidate=best, cue_checkpoint=str(CKPT[size].name), adapters=files)))
    print("final candidate", best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["features", "nested", "final"])
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    if a.what == "features":
        features()
    elif a.what == "nested":
        nested(a.tiny)
    else:
        final_model()
