"""Train the AYL cue model: AADD's WhisperFrameModel on whisper-small with a head over the planted cues of
experiments/ayl/cues.py, on 8 s windows of LibriSpeech, with AADD's masked loss and AADD's degradations as nuisance.

Data:
  train       LibriSpeech train-clean-100 (251 speakers)
  validation  LibriSpeech dev-clean (40 other speakers), 400 fixed windows, chooses the checkpoint
  test        LibriSpeech test-clean (40 other speakers), scored only by eval_cues.py after training

Usage:
  python experiments/ayl/train_cues.py --steps 60000          resumes from results/ayl-cues/last.pt if present
  python experiments/ayl/train_cues.py --steps 40 --tiny      a short check of the whole loop

Checkpoints (best.pt by validation macro AUC, last.pt every --save-every steps with optimiser state) go to
experiments/results/ayl-cues/, which git ignores. The training log and a provenance record are written there too.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))

from cues import CUES, SR, CueSynth

LS = HERE.parent / "cache/librispeech/LibriSpeech"
OUT = HERE.parent / "results/ayl-cues"
BACKBONE = "openai/whisper-small"
RANGES = "train"
SECONDS = 8.0
SOURCE_S = 11.2


def speech_index(split, min_s=6.0, limit=None):
    """[(path, speaker, n_samples)] for every utterance of at least min_s seconds, sorted for determinism."""
    out = []
    for f in sorted((LS / split).rglob("*.flac"))[:limit]:
        n = sf.info(f).frames
        if n >= min_s * SR:
            out.append((str(f), f.parts[-3], n))
    return out


def load(path):
    w, sr = sf.read(path, dtype="float32")
    assert sr == SR
    return w


def source(index, rng, cache=None):
    """A clean source of SOURCE_S seconds: one long utterance, or two of the same speaker joined in silence."""
    need = int(SOURCE_S * SR)
    i = int(rng.integers(len(index)))
    path, spk, n = index[i]
    w = load(path)
    while len(w) < need:
        same = [j for j, r in enumerate(index) if r[1] == spk and j != i] if cache is None else cache[spk]
        j = same[int(rng.integers(len(same)))] if len(same) else i
        gap = np.zeros(int(rng.uniform(0.15, 0.5) * SR), np.float32)
        w = np.concatenate([w, gap, load(index[j][0])])
    o = int(rng.integers(0, len(w) - need + 1))
    return w[o : o + need]


def nuisance(babble_paths, seed):
    from aadd.v3.synth import Assets, Synthesizer
    from train_detectors import synth_rirs

    rng = np.random.default_rng(seed)
    babble = [load(p) for p in babble_paths]
    return Synthesizer(Assets(noises=[], music=[], rirs=synth_rirs(rng), babble=babble), seconds=SECONDS,
                       class_weights={"pitch_shift": 0.0, "time_stretch": 0.0})


class CueWindows(Dataset):
    def __init__(self, index, seed, length, babble_paths, offset=0, ranges=None, matched=False):
        self.index, self.seed, self.length, self.babble, self.offset = index, seed, length, babble_paths, offset
        self.ranges = ranges or RANGES
        self.matched = matched
        self.by_spk = {}
        for j, r in enumerate(index):
            self.by_spk.setdefault(r[1], []).append(j)
        self.syn = None

    def __len__(self):
        return self.length - self.offset

    def __getitem__(self, i):
        if self.syn is None:
            self.syn = CueSynth(seconds=SECONDS, ranges=self.ranges, matched=self.matched, nuisance=nuisance(self.babble, self.seed))
        rng = np.random.default_rng([self.seed, i + self.offset])
        x, y, ig, sham, _ = self.syn.make(source(self.index, rng, self.by_spk), rng)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(ig), torch.from_numpy(sham)


def masked_bce(logits, y, ig, pos_weight=None):
    l = F.binary_cross_entropy_with_logits(logits.float(), y.float(), reduction="none", pos_weight=pos_weight)
    keep = (~ig).float()
    return (l * keep).sum() / keep.sum().clamp(min=1)


def auc(s, t):
    if t.min() == t.max():
        return float("nan")
    r = s.argsort().argsort().astype(np.float64) + 1
    npos, nneg = (t == 1).sum(), (t == 0).sum()
    return float((r[t == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def frame_scores(p, y, ig, sham):
    """Per-cue frame AUC with ignored frames left out, the macro mean, and the sham check: for each cue, the AUC
    of planted frames against sham-edited frames without that cue (0.5 would mean the cue is not told apart from
    the editing itself) and the mean probability on sham frames."""
    per, sham_auc, sham_p = {}, {}, {}
    for j, c in enumerate(CUES):
        m = ~ig[..., j]
        per[c] = auc(p[..., j][m], y[..., j][m])
        if c == "pause":
            continue
        neg = m & sham & (y[..., j] == 0)
        pos = m & (y[..., j] == 1)
        if neg.sum() and pos.sum():
            sham_auc[c] = auc(np.concatenate([p[..., j][pos], p[..., j][neg]]), np.r_[np.ones(pos.sum()), np.zeros(neg.sum())])
            sham_p[c] = float(p[..., j][neg].mean())
    vals = [v for v in per.values() if v == v]
    return dict(macro_auc=float(np.mean(vals)) if vals else float("nan"), auc=per, auc_vs_sham=sham_auc, mean_p_on_sham=sham_p)


def fixed_set(index, seed, n, babble_paths, ranges=None, matched=False):
    ds = CueWindows(index, seed, n, babble_paths, ranges=ranges, matched=matched)
    xs, ys, igs, shs = zip(*[ds[i] for i in range(n)], strict=True)
    return torch.stack(xs), torch.stack(ys).numpy(), torch.stack(igs).numpy(), torch.stack(shs).numpy()


@torch.no_grad()
def predict(model, X, dev, bs=8):
    model.eval()
    P = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            P.append(torch.sigmoid(model(X[i : i + bs].to(dev)).float()).cpu().numpy())
    model.train()
    return np.concatenate(P)


def build(pretrained=True, backbone=None):
    from aadd.v3.model import WhisperFrameModel

    return WhisperFrameModel(backbone=backbone or BACKBONE, n_classes=len(CUES), seconds=SECONDS, pretrained=pretrained).float()


def snapshot(repo):
    from huggingface_hub import scan_cache_dir

    for r in scan_cache_dir().repos:
        if r.repo_id == repo:
            return sorted(rv.commit_hash for rv in r.revisions)
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--val-windows", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--backbone", default=BACKBONE)
    ap.add_argument("--ranges", default=RANGES, choices=["train", "wide"])
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--matched", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    limit = 300 if a.tiny else None
    train = speech_index("train-clean-100" if not a.tiny else "test-clean", limit=limit)
    val = speech_index("dev-clean" if not a.tiny else "test-clean", limit=limit)
    if a.tiny:
        spk = sorted({r[1] for r in train})
        train = [r for r in train if r[1] in spk[: len(spk) // 2]]
        val = [r for r in val if r[1] in spk[len(spk) // 2 :]]
        a.val_windows = min(a.val_windows, 24)
    rng = np.random.default_rng(a.seed)
    babble = [train[i][0] for i in rng.choice(len(train), min(40, len(train)), replace=False)]
    print(f"train {len(train)} utterances, {len({r[1] for r in train})} speakers. validation {len(val)} utterances, "
          f"{len({r[1] for r in val})} speakers. device {dev}", flush=True)
    vX, vY, vIG, vSH = fixed_set(val, a.seed + 1, a.val_windows, [v[0] for v in val[:40]], ranges=a.ranges, matched=a.matched)
    model = build(backbone=a.backbone).to(dev)
    if a.grad_checkpointing:
        model.encoder.gradient_checkpointing_enable()
    backbone = [p for n_, p in model.named_parameters() if n_.startswith("encoder.") and p.requires_grad]
    head = [p for n_, p in model.named_parameters() if not n_.startswith("encoder.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": head, "lr": a.lr_head}, {"params": backbone, "lr": a.lr}], weight_decay=0.01)
    base = [g["lr"] for g in opt.param_groups]
    start, hist, best = 0, [], -1.0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["opt"])
        start, hist, best = ck["step"], ck["hist"], ck["best"]
        print(f"resumed at step {start}, best validation macro AUC {best:.4f}", flush=True)
    ds = CueWindows(train, a.seed, a.steps * a.bs, babble, offset=start * a.bs, ranges=a.ranges, matched=a.matched)
    dl = DataLoader(ds, batch_size=a.bs, num_workers=a.workers, pin_memory=dev.type == "cuda",
                    persistent_workers=a.workers > 0, shuffle=False)
    meta = dict(args=vars(a), backbone=a.backbone, backbone_snapshots=snapshot(a.backbone), cues=CUES,
                train_utterances=len(train), val_utterances=len(val), torch=torch.__version__)
    t0, tl = time.time(), []
    model.train()
    step = start
    for x, y, ig, _ in dl:
        step += 1
        f = step / a.warmup if step < a.warmup else 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.steps - a.warmup)))
        for g, b in zip(opt.param_groups, base, strict=True):
            g["lr"] = b * f
        x, y, ig = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), ig.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss = masked_bce(model(x), y, ig)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tl.append(loss.item())
        if step % 50 == 0:
            print(f"step {step} loss {np.mean(tl[-50:]):.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            sc = frame_scores(predict(model, vX, dev), vY, vIG, vSH)
            hist.append(dict(step=step, loss=float(np.mean(tl[-a.eval_every :])), **sc))
            mark = ""
            if sc["macro_auc"] > best:
                best, mark = sc["macro_auc"], " *"
                torch.save(dict(state_dict=model.state_dict(), meta=dict(meta, step=step, val=sc)), out / "best.pt")
            print(f"EVAL step {step} macro AUC {sc['macro_auc']:.4f} " + " ".join(f"{k} {v:.3f}" for k, v in sc["auc"].items()) + mark, flush=True)
            (out / "train_log.json").write_text(json.dumps(dict(meta=meta, history=hist, best=best), indent=1))
        if step % a.save_every == 0 or step == a.steps:
            torch.save(dict(state_dict=model.state_dict(), opt=opt.state_dict(), step=step, hist=hist, best=best), last.with_suffix(".tmp"))
            last.with_suffix(".tmp").replace(last)
        if step >= a.steps:
            break
    from ways.provenance import manifest

    prov = manifest(seeds=dict(train=a.seed, validation=a.seed + 1), models=[a.backbone],
                    extra=dict(script="experiments/ayl/train_cues.py", args=vars(a), steps_done=step, resumed_from=start,
                               best_val_macro_auc=best, wall_min_this_run=round((time.time() - t0) / 60, 1)))
    (out / "provenance__train.json").write_text(json.dumps(prov, indent=1, default=str) + "\n")
    print(f"done: best validation macro AUC {best:.4f} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
