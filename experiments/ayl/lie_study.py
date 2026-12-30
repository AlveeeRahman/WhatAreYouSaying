"""The voice and words arms of the study pre-registered in research/ayl/model-prereg.md, on the Real-life Trial set.

Usage:
  python experiments/ayl/lie_study.py extract     GPU: encoder features, cue outputs and AADD flags for every clip and
                                                  every pre-registered variant, cached in experiments/cache/ayl-trial
  python experiments/ayl/lie_study.py words       GPU: the words model (Qwen3-8B, zero-shot, fixed prompt), cached
  python experiments/ayl/lie_study.py analyze     CPU: every hypothesis, baseline and control, written to
                                                  experiments/results/ayl/lie_study.json with its provenance

The set stays in the ignored cache. Case names are hashed when read and never printed or stored. Only aggregate
numbers reach the results folder.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))

from audit_trial import audio, channel_features, load
from cues import CUES, FRAME, SR, background, runs, silent_frames

ROOT = HERE.parent / "cache/ayl-trial"
OUT = HERE.parent / "results/ayl"
CUE_CKPT = HERE.parent / "results/ayl-cues/best.pt"
LLM = "Qwen/Qwen3-8B"
LLM_REV = "b968826d9c46dd6066d109eabc6255188de91218"
WIN, HOPW = 8 * SR, 7 * SR
FOLD_SEED, BOOT_SEED, PERM_SEED = 11, 505, 606
BOOT, PERM = 2000, 1000
FILLERS = {"um", "uh", "ah", "er"}
VARIANTS = ["orig", "background", "pnorm", "pc_pitch", "pc_pitch_pnorm", "pc_hum"]
SYSTEM = ("You will read a transcript of a person speaking in a courtroom or a recorded statement. Decide whether the "
          "statement is truthful or deceptive. Answer with one word, Truthful or Deceptive.")


def median_st(x):
    import librosa

    f0, v, _ = librosa.pyin(x, fmin=60, fmax=500, sr=SR, frame_length=1024, hop_length=320)
    f = f0[v & np.isfinite(f0)]
    return float(np.median(12 * np.log2(f / 100.0))) if len(f) > 20 else float("nan")


def shift(x, st):
    import librosa

    return librosa.effects.pitch_shift(x, sr=SR, n_steps=float(st), n_fft=1024).astype(np.float32)[: len(x)]


def add_hum(x, rng):
    sil = silent_frames(x)
    n = len(sil) * FRAME
    sp = x[:n].reshape(-1, FRAME)[~sil] if (~sil).any() else x[None]
    lev = np.sqrt(np.mean(sp.astype(np.float64) ** 2)) * 10 ** (-15 / 20)
    t = np.arange(len(x)) / SR
    return (x + lev * np.sqrt(2) * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 2 * np.pi))).astype(np.float32)


def speech_to_background(x, rng):
    sil = silent_frames(x)
    y = x.copy()
    bg = background(x, len(x), rng)
    for a, b in runs(~sil):
        y[a * FRAME : b * FRAME] = bg[a * FRAME : b * FRAME]
    return y


def variant(name, x, label, med, target, rng):
    if name == "orig":
        return x
    if name == "background":
        return speech_to_background(x, rng)
    if name == "pnorm":
        return shift(x, target - med) if med == med else x
    if name == "pc_pitch":
        return shift(x, 2.0) if label == 1 else x
    if name == "pc_pitch_pnorm":
        y = shift(x, 2.0) if label == 1 else x
        m = med + 2.0 if label == 1 else med
        return shift(y, target - m) if med == med else y
    if name == "pc_hum":
        return add_hum(x, rng) if label == 1 else x
    raise ValueError(name)


def windows(x):
    n = len(x)
    starts = list(range(0, max(n - WIN, 0) + 1, HOPW))
    if starts[-1] + WIN < n:
        starts.append(n - WIN)
    out, valid = [], []
    for s in starts:
        w = x[s : s + WIN]
        valid.append(min(len(w), WIN) // FRAME)
        out.append(np.pad(w, (0, WIN - len(w))))
    return np.stack(out).astype(np.float32), valid, starts


def encode(model, x, dev):
    """Clip-level pooled features (mean and std over frames of the layer-weighted encoder output), and frame-level cue
    probabilities on the 20 ms grid, averaged where windows overlap."""
    import torch

    W, valid, starts = windows(x)
    nf = int(np.ceil(len(x) / FRAME))
    probs = np.zeros((nf + WIN // FRAME, len(CUES)))
    cnt = np.zeros(len(probs))
    pooled, weights = [], []
    with torch.no_grad():
        for i in range(0, len(W), 4):
            xb = torch.from_numpy(W[i : i + 4]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                hs = model.encoder(model.frontend(xb), output_hidden_states=True).hidden_states
                w = torch.softmax(model.layer_w.float(), 0)
                h = sum(w[k] * hs[k].float() for k in range(len(hs)))
                logit = model.out(model.head(model.norm(h).transpose(1, 2)).transpose(1, 2))
            h, p = h.float().cpu().numpy(), torch.sigmoid(logit.float()).cpu().numpy()
            for j in range(len(xb)):
                v = valid[i + j]
                hv = h[j, :v]
                pooled.append(np.concatenate([hv.mean(0), hv.std(0)]))
                weights.append(v)
                f0 = starts[i + j] // FRAME
                probs[f0 : f0 + v] += p[j, :v]
                cnt[f0 : f0 + v] += 1
    feat = np.average(np.stack(pooled), axis=0, weights=np.asarray(weights, float))
    return feat.astype(np.float32), (probs[:nf] / np.maximum(cnt[:nf], 1)[:, None]).astype(np.float32)


def cue_summary(x, probs):
    sil = silent_frames(x)
    n = min(len(sil), len(probs))
    probs, sil = probs[:n], sil[:n]
    sp = ~sil if (~sil).any() else np.ones(n, bool)
    out = {}
    for j, c in enumerate(CUES):
        out[f"{c}_mean"] = float(probs[sp, j].mean())
        out[f"{c}_share"] = float((probs[sp, j] > 0.5).mean())
    out["filled_pause_events"] = int(sum(1 for a, b in runs(probs[:, CUES.index("filled_pause")] > 0.5) if b - a >= 5))
    return out


def extract():
    import torch
    from aadd.infer import Detector
    from train_cues import build

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = load()
    ck = torch.load(CUE_CKPT, map_location="cpu", weights_only=False)
    models = {}
    cue = build(pretrained=False)
    cue.load_state_dict(ck["state_dict"])
    models["cue"] = cue.to(dev).eval()
    models["raw"] = build(pretrained=True).to(dev).eval()
    det = Detector(model="v3", device=str(dev), threshold=0.5, resolution=0.02)
    hum_j = list(det.classes).index("hum")
    xs = [audio(c["path"]) for c in clips]
    meds = [median_st(x) for x in xs]
    target = float(np.nanmedian(meds))
    rng = np.random.default_rng(BOOT_SEED)
    for name in VARIANTS:
        path = ROOT / f"lie_features__{name}.npz"
        if path.exists():
            print("cached", name, flush=True)
            continue
        F = {k: [] for k in models}
        from ayl.measure import speech_regions

        summ, aadd_flag, aadd_hum, var_meds, chan, dur = [], [], [], [], [], []
        for k, (c, x) in enumerate(zip(clips, xs, strict=True)):
            y = variant(name, x, c["label"], meds[k], target, rng)
            for m, model in models.items():
                f, p = encode(model, y, dev)
                F[m].append(f)
                if m == "cue":
                    summ.append(cue_summary(y, p))
            fp = np.asarray(det.predict(y, SR).frame_probs, np.float32)
            aadd_flag.append(float((fp >= 0.5).any(1).mean()))
            aadd_hum.append(float((fp[:, hum_j] >= 0.5).mean()))
            var_meds.append(median_st(y) if name in ("pc_pitch", "pnorm", "pc_pitch_pnorm") else meds[k])
            ch = channel_features(y, speech_regions(y, SR))
            chan.append([ch[c] for c in ("noise_floor", "spec_slope", "rolloff", "gap_level")])
            dur.append(len(y) / SR)
            print(f"{name} {k + 1}/{len(clips)}", flush=True)
        np.savez(path, cue=np.stack(F["cue"]), raw=np.stack(F["raw"]), summary=json.dumps(summ),
                 aadd_flagged=np.array(aadd_flag), aadd_hum=np.array(aadd_hum), median_st=np.array(var_meds),
                 channel=np.array(chan, float), duration=np.array(dur))


def words():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = ROOT / "lie_words.npz"
    clips = load()
    tok = AutoTokenizer.from_pretrained(LLM, revision=LLM_REV)
    model = AutoModelForCausalLM.from_pretrained(LLM, revision=LLM_REV, dtype=torch.bfloat16, device_map="cuda").eval()
    ids = {lab: tok.encode(lab, add_special_tokens=False)[0] for lab in ("Truthful", "Deceptive")}
    scores = []
    for k, c in enumerate(clips):
        msgs = [dict(role="system", content=SYSTEM), dict(role="user", content=f"Transcript: {c['text'].strip()}. Answer:")]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        with torch.no_grad():
            logits = model(**tok(text, return_tensors="pt").to("cuda")).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        pt, pd = float(lp[ids["Truthful"]].exp()), float(lp[ids["Deceptive"]].exp())
        scores.append(pd / (pt + pd))
        print(f"words {k + 1}/{len(clips)}", flush=True)
    np.savez(path, p_deceptive=np.array(scores), token_ids=json.dumps(ids))


def auroc(y, s):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s))


def oof(X, y, g, seed=FOLD_SEED):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, float)
    X = np.where(np.isfinite(X), X, np.nanmedian(X, 0))
    p = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
        m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def case_boot(y, scores, g, rng, n=BOOT):
    """Bootstrap over cases. scores is a dict of name to clip scores, resampled together."""
    cases = np.unique(g)
    idx = {c: np.nonzero(g == c)[0] for c in cases}
    out = {k: [] for k in scores}
    for _ in range(n):
        sel = np.concatenate([idx[c] for c in rng.choice(cases, len(cases), replace=True)])
        if y[sel].min() == y[sel].max():
            continue
        for k, s in scores.items():
            out[k].append(auroc(y[sel], s[sel]))
    return {k: np.array(v) for k, v in out.items()}


def summarise(y, s, g, rng):
    b = case_boot(y, {"s": s}, g, rng)["s"]
    return dict(auroc=auroc(y, s), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                lower_one_sided_95=float(np.percentile(b, 5)), p_boot_one_sided=float((b <= 0.5).mean()))


def paired(y, s1, s0, g, rng):
    b = case_boot(y, {"a": s1, "b": s0}, g, rng)
    d = b["a"] - b["b"]
    return dict(diff=auroc(y, s1) - auroc(y, s0), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                lower_one_sided_95=float(np.percentile(d, 5)), p_one_sided=float((d <= 0).mean()))


def perm_test(y, fn, obs, rng, n=PERM):
    null = np.array([fn(rng.permutation(y)) for _ in range(n)])
    return dict(p=float((1 + (null >= obs).sum()) / (1 + n)), null_mean=float(null.mean()), null_p95=float(np.percentile(null, 95)))


def analyze():
    from scipy.stats import spearmanr

    t0 = time.time()
    clips = load()
    y = np.array([c["label"] for c in clips])
    g = np.array([c["group"] for c in clips])
    rows = json.loads((ROOT / "features.json").read_text())
    V = {n: np.load(ROOT / f"lie_features__{n}.npz") for n in VARIANTS}
    S = {n: json.loads(str(V[n]["summary"])) for n in VARIANTS}
    rng = np.random.default_rng(BOOT_SEED)
    prng = np.random.default_rng(PERM_SEED)
    res = dict(clips=len(y), deceptive=int(y.sum()), case_groups=len(np.unique(g)), fold_seed=FOLD_SEED)

    voice = oof(V["orig"]["cue"], y, g)
    raw = oof(V["orig"]["raw"], y, g)
    cue_cols = [f"{c}_{k}" for c in CUES for k in ("mean", "share")]
    cue_out = oof([[r[c] for c in cue_cols] for r in S["orig"]], y, g)
    pitch_only = oof([[r["f0_median"]] for r in rows], y, g)
    channel = oof(V["orig"]["channel"], y, g)
    length = oof(np.c_[V["orig"]["duration"], [len(c["text"].split()) for c in clips]], y, g)
    background_only = oof(V["background"]["cue"], y, g)

    res["H2_voice"] = summarise(y, voice, g, rng)
    res["H2_voice"]["permutation"] = perm_test(y, lambda yy: auroc(yy, oof(V["orig"]["cue"], yy, g)), res["H2_voice"]["auroc"], prng)
    res["H2_voice"]["vs_median_pitch"] = paired(y, voice, pitch_only, g, rng)
    res["H2_voice"]["vs_background_only"] = paired(y, voice, background_only, g, rng)
    res["H2_voice"]["stability_fold_seeds_12_15"] = [auroc(y, oof(V["orig"]["cue"], y, g, seed=s)) for s in (12, 13, 14, 15)]
    h2 = res["H2_voice"]
    res["H2_passed"] = bool(h2["lower_one_sided_95"] > 0.5 and h2["permutation"]["p"] < 0.05)
    res["H2_beyond_speaker_and_channel"] = bool(res["H2_passed"] and h2["vs_median_pitch"]["lower_one_sided_95"] > 0
                                                and h2["vs_background_only"]["lower_one_sided_95"] > 0)

    fp_model = np.array([r["filled_pause_events"] for r in S["orig"]])
    fp_text = np.array([sum(w.strip(".,!?\"'").lower() in FILLERS for w in c["text"].split()) for c in clips])
    rho = float(spearmanr(fp_model, fp_text).statistic)
    cases = np.unique(g)
    idx = {c: np.nonzero(g == c)[0] for c in cases}
    bs = []
    for _ in range(BOOT):
        sel = np.concatenate([idx[c] for c in rng.choice(cases, len(cases), replace=True)])
        bs.append(spearmanr(fp_model[sel], fp_text[sel]).statistic)
    bs = np.array([b for b in bs if b == b])
    res["H1r_fillers"] = dict(spearman=rho, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                              p_one_sided=float((bs <= 0).mean()), clips_with_transcript_fillers=int((fp_text > 0).sum()))

    res["H3_cue_training"] = paired(y, voice, raw, g, rng)
    res["H3_cue_training"]["raw_encoder"] = summarise(y, raw, g, rng)

    h4 = np.array([r["pitch_up_mean"] for r in S["orig"]])
    res["H4_zero_shot_pitch_up"] = summarise(y, h4, g, rng)
    res["H4_zero_shot_pitch_up"]["permutation"] = perm_test(y, lambda yy: auroc(yy, h4), auroc(y, h4), prng)

    wpath = ROOT / "lie_words.npz"
    if wpath.exists():
        wd = np.load(wpath)["p_deceptive"]
        res["H5_words"] = summarise(y, wd, g, rng)
        res["H5_words"]["permutation"] = perm_test(y, lambda yy: auroc(yy, wd), auroc(y, wd), prng)
        res["H5_words"]["share_called_deceptive"] = float((wd > 0.5).mean())

        def ranks(s, ref):
            return np.array([(ref < v).mean() for v in s])
        from sklearn.model_selection import StratifiedGroupKFold
        fused = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=FOLD_SEED).split(voice, y, g):
            fused[te] = 0.5 * (ranks(voice[te], voice[tr]) + ranks(wd[te], wd[tr]))
        res["exploratory_fused"] = summarise(y, fused, g, rng)

    h1 = None
    cpath = OUT / "cues_test.json"
    if cpath.exists():
        ct = json.loads(cpath.read_text())
        h1 = 0.0 if ct.get("H1_rule_met") else 1.0
        res["H1_rule_met"] = ct.get("H1_rule_met")
    fam = dict(H1=h1, H1r=res["H1r_fillers"]["p_one_sided"], H3=res["H3_cue_training"]["p_one_sided"],
               H4=res["H4_zero_shot_pitch_up"]["permutation"]["p"], H5=res.get("H5_words", {}).get("permutation", {}).get("p"))
    fpath = OUT / "lie_finetune.json"
    if fpath.exists():
        ft = json.loads(fpath.read_text())
        fam["H6"] = ft["H6_nested"]["p_boot_one_sided"]
        res["H6_nested"] = ft["H6_nested"]
        res["H6_chosen"] = ft["chosen"]
    keys = [k for k, v in fam.items() if v is not None]
    ps = [fam[k] for k in keys]
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    res["secondary_holm"] = {k: dict(p=fam[k], p_holm=float(adj[i]), passed=bool(adj[i] < 0.05)) for i, k in enumerate(keys)}

    res["exploratory"] = dict(
        cue_output_model=summarise(y, cue_out, g, rng),
        median_pitch_only=summarise(y, pitch_only, g, rng),
        channel_only=summarise(y, channel, g, rng),
        length_only=summarise(y, length, g, rng),
        background_only=summarise(y, background_only, g, rng),
        pitch_normalised_voice=summarise(y, oof(V["pnorm"]["cue"], y, g), g, rng),
        zero_shot_other_cues={c: auroc(y, np.array([r[f"{c}_mean"] for r in S["orig"]])) for c in CUES if c != "pitch_up"},
        aadd_flagged_share_auroc=auroc(y, V["orig"]["aadd_flagged"]),
        voice_score_vs_aadd_flagged_spearman=float(spearmanr(voice, V["orig"]["aadd_flagged"]).statistic),
    )
    md = V["pc_pitch"]["median_st"] - V["orig"]["median_st"]
    pc_voice = oof(V["pc_pitch"]["cue"], y, g)
    pc_voice_norm = oof(V["pc_pitch_pnorm"]["cue"], y, g)
    hum_share = V["pc_hum"]["aadd_hum"][y == 1]
    res["positive_control_pitch"] = dict(
        manipulation_median_shift_st=float(np.nanmedian(md[y == 1])), manipulation_ok=bool(1.5 <= np.nanmedian(md[y == 1]) <= 2.5),
        voice_auroc=auroc(y, pc_voice), voice_auroc_after_pitch_normalised=auroc(y, pc_voice_norm),
        passed=bool(auroc(y, pc_voice) >= 0.90 and abs(auroc(y, pc_voice_norm) - res["H2_voice"]["auroc"]) <= 0.05))
    chan_hum = oof(V["pc_hum"]["channel"], y, g)
    hc = res["positive_control_hum"] = dict(
        manipulation_mean_hum_frame_share=float(hum_share.mean()),
        aadd_hum_share_auroc=auroc(y, V["pc_hum"]["aadd_hum"]),
        channel_auroc=auroc(y, chan_hum),
        voice_auroc=auroc(y, oof(V["pc_hum"]["cue"], y, g)))
    hc["manipulation_ok"] = bool(hc["manipulation_mean_hum_frame_share"] >= 0.9)
    hc["passed"] = bool(hc["channel_auroc"] >= 0.90 and hc["aadd_hum_share_auroc"] >= 0.90)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lie_study.json").write_text(json.dumps(res, indent=1) + "\n")
    from ways.provenance import manifest

    prov = manifest(inputs={f"features_{n}": str(ROOT / f"lie_features__{n}.npz") for n in VARIANTS} | ({"words": str(wpath)} if wpath.exists() else {}),
                    seeds=dict(folds=FOLD_SEED, boot=BOOT_SEED, perm=PERM_SEED), models={LLM: LLM_REV},
                    extra=dict(script="experiments/ayl/lie_study.py analyze", wall_s=round(time.time() - t0, 1)))
    (OUT / "provenance__lie_study.json").write_text(json.dumps(prov, indent=1, default=str) + "\n")
    print(json.dumps({k: res[k] for k in ("H2_voice", "H2_passed", "secondary_holm")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["extract", "words", "analyze"])
    a = ap.parse_args()
    {"extract": extract, "words": words, "analyze": analyze}[a.what]()
