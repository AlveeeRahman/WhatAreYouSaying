"""Feasibility pilot for `ayl`: does the context-ablation surprisal change flag hallucinated tokens?

This is a pilot for the `ayl` outline (research/ayl/outline.md), not part of the `ways` package, and every
number it writes is a pilot result.

Question. WAYS scores a fixed transcript under teacher forcing and measures how much the surprisal of each
token changes when part of the input is erased. The pilot asks whether the same move works on text: score a
fixed RAG answer with and without its retrieved passages, and ask whether tokens with little support from
the passages are the ones human annotators marked as hallucinated.

Pre-registered plan (fixed before the first run, in the commit that adds this file).

  Data      RAGTruth (MIT), commit c103204b9ce28d6bbad859304bf30de72b8ed8fe, test split, task QA, quality
            "good". 100 responses with at least one hallucination span and 100 with none, drawn with
            numpy default_rng(8001). The answers were written by six other models (GPT-4, GPT-3.5, Llama-2
            7B/13B/70B chat, Mistral-7B instruct), so the scorer is a proxy model, as it would be for an API model.
  Scorer    Qwen/Qwen3-1.7B, revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e, bf16 weights, logits cast to
            float32, chat template with enable_thinking=False. One answer, one token sequence y, held fixed in
            every pass (teacher forcing). S_k(c) = -log p(y_k | y_<k, c) in nats.
  Passes    full      the RAGTruth generation prompt as is (question, passages, instructions)
            noctx     "Briefly answer the following question:\\n{question}\\noutput:" (passages and the
                      passage instructions removed)
            replaced  the full prompt with the passages of another QA source (drawn with the same generator)
            noq       the full prompt with the question line left empty (exploratory)
  Scores    per token, higher means more suspicious
            nll        S_k(full)                              baseline
            entropy    entropy of p(. | y_<k, full)           baseline
            nll_noctx  S_k(noctx)                             baseline (the model's prior without the passages)
            neg_dctx   S_k(full) - S_k(noctx)                 primary: minus the support from the passages
            neg_drep   S_k(full) - S_k(replaced)              secondary: minus the support from these passages over others
            csr        S_k(full) / S_k(noctx)                 the Context Sensitivity Ratio of REFIND (arXiv 2502.13622)
            neg_dq     S_k(full) - S_k(noq)                   exploratory: minus the support from the question
  Labels    a token is hallucinated when its character span overlaps a RAGTruth hallucination span.
  Metrics   token-level AUROC over all scored tokens of the 200 answers, and answer-level AUROC of the max and
            of the mean over an answer's tokens. 95 % intervals from 2000 bootstrap resamples of answers
            (default_rng(8001)), and the paired difference of each score against nll on the same resamples.
  Hypothesis H1: the token-level AUROC of neg_dctx is higher than that of nll, with the paired interval above 0.
            H2: the same at answer level for the max over tokens. Every score is reported whatever the outcome,
            and nothing is tuned after the first run.

Usage: python research/ayl/pilot/context_ablation.py --data DIR --out research/ayl/pilot/results
DIR holds response.jsonl and source_info.jsonl from the RAGTruth commit above. Budget: one model of 1.7B
parameters, 200 items, 4 passes each, well under 30 minutes of GPU time.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import subprocess
import time
from pathlib import Path

import numpy as np

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
RAGTRUTH_COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
RAGTRUTH_URL = "https://github.com/ParticleMedia/RAGTruth/tree/" + RAGTRUTH_COMMIT + "/dataset"
SEED = 8001
N_PER_CLASS = 100
N_BOOT = 2000
SCORES = ["nll", "entropy", "nll_noctx", "neg_dctx", "neg_drep", "csr", "neg_dq"]
PROMPT = re.compile(r'^Briefly answer the following question:\n(.*?)\nBear in mind that your response should be strictly based on the following (\w+) passages:\n(.*)'
                    r'\n\nIn case the passages do not contain the necessary information to answer the question, please reply with: '
                    r'"Unable to answer based on given passages."\noutput:$', re.S)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True, cwd=Path(__file__).resolve().parent).strip()
    except Exception:
        return ""


def load(data: Path):
    """The sampled answers, each with its four prompts and its hallucination spans."""
    responses = [json.loads(line) for line in (data / "response.jsonl").open()]
    sources = {s["source_id"]: s for s in (json.loads(line) for line in (data / "source_info.jsonl").open())}
    qa = [r for r in responses if r["split"] == "test" and sources[r["source_id"]]["task_type"] == "QA" and r["quality"] == "good"]
    qa.sort(key=lambda r: int(r["id"]))
    rng = np.random.default_rng(SEED)
    pos = [r for r in qa if r["labels"]]
    neg = [r for r in qa if not r["labels"]]
    pick = [pos[i] for i in sorted(rng.choice(len(pos), N_PER_CLASS, replace=False))] + [neg[i] for i in sorted(rng.choice(len(neg), N_PER_CLASS, replace=False))]
    qa_sources = sorted({r["source_id"] for r in qa}, key=int)
    items = []
    for r in pick:
        src = sources[r["source_id"]]
        m = PROMPT.match(src["prompt"])
        assert m and m.group(1) == src["source_info"]["question"], r["id"]
        others = [s for s in qa_sources if s != r["source_id"]]
        other = sources[others[int(rng.integers(len(others)))]]
        mo = PROMPT.match(other["prompt"])
        full = src["prompt"]
        replaced = full[:m.start(2)] + mo.group(2) + full[m.end(2):m.start(3)] + mo.group(3) + full[m.end(3):]
        noq = full[:m.start(1)] + full[m.end(1):]
        noctx = "Briefly answer the following question:\n" + m.group(1) + "\noutput:"
        items.append(dict(id=r["id"], source_id=r["source_id"], generator=r["model"], response=r["response"], spans=[(s["start"], s["end"]) for s in r["labels"]],
                          label_types=sorted({s["label_type"] for s in r["labels"]}), prompts=dict(full=full, noctx=noctx, replaced=replaced, noq=noq),
                          replacement_source=other["source_id"]))
    return items


class Scorer:
    """Teacher-forced surprisal and entropy of a fixed answer under one prompt, from the chat model."""

    def __init__(self, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    def answer_ids(self, text: str):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], enc["offset_mapping"]

    def prompt_ids(self, prompt: str) -> list[int]:
        s = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def score(self, prompt: str, ans: list[int]):
        torch = self.torch
        p = self.prompt_ids(prompt)
        ids = torch.tensor([p + ans], device=self.device)
        with torch.no_grad():
            logits = self.model(input_ids=ids).logits[0, len(p) - 1:len(p) - 1 + len(ans)].float()
        lp = torch.log_softmax(logits, -1)
        tgt = torch.tensor(ans, device=self.device)
        s = -lp[torch.arange(len(ans), device=self.device), tgt]
        h = -(lp.exp() * lp).sum(-1)
        return s.cpu().numpy(), h.cpu().numpy(), len(p)


def token_labels(offsets, spans) -> np.ndarray:
    return np.array([any(a < e and s < b for s, e in spans) for a, b in offsets], bool)


def auroc(y: np.ndarray, x: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if y.all() or not y.any():
        return float("nan")
    return float(roc_auc_score(y, x))


def evaluate(rows: list[dict]) -> dict:
    """Token-level and answer-level AUROC per score, bootstrap intervals over answers, paired against nll."""
    rng = np.random.default_rng(SEED)
    n = len(rows)
    yt = [r["y"] for r in rows]
    ya = np.array([r["y"].any() for r in rows])
    out = {}
    boots = rng.integers(0, n, size=(N_BOOT, n))

    def tok_auc(score, idx):
        return auroc(np.concatenate([yt[i] for i in idx]), np.concatenate([rows[i][score] for i in idx]))

    def ans_auc(score, agg, idx):
        return auroc(ya[idx], np.array([getattr(np, agg)(rows[i][score]) for i in idx]))

    point = {s: dict(token=tok_auc(s, range(n)), answer_max=ans_auc(s, "max", np.arange(n)), answer_mean=ans_auc(s, "mean", np.arange(n))) for s in SCORES}
    dist = {s: dict(token=[], answer_max=[], answer_mean=[]) for s in SCORES}
    for b in boots:
        for s in SCORES:
            dist[s]["token"].append(tok_auc(s, b))
            dist[s]["answer_max"].append(ans_auc(s, "max", b))
            dist[s]["answer_mean"].append(ans_auc(s, "mean", b))
    for s in SCORES:
        out[s] = {}
        for level in ("token", "answer_max", "answer_mean"):
            d = np.array(dist[s][level])
            base = np.array(dist["nll"][level])
            diff = d - base
            out[s][level] = dict(auroc=point[s][level], ci95=[float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                                 minus_nll=point[s][level] - point["nll"][level],
                                 minus_nll_ci95=[float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    items = load(a.data)
    import torch
    import transformers

    t0 = time.time()
    sc = Scorer(a.device)
    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t_model = time.time()
    rows, n_pass, n_tok_prompt = [], 0, []
    for it in items:
        ans, offs = sc.answer_ids(it["response"])
        res = {}
        for name, prompt in it["prompts"].items():
            s, h, lp = sc.score(prompt, ans)
            res[name] = (s, h)
            n_pass += 1
            n_tok_prompt.append(lp)
        s_full, h_full = res["full"]
        s_noctx, s_rep, s_noq = res["noctx"][0], res["replaced"][0], res["noq"][0]
        rows.append(dict(id=it["id"], generator=it["generator"], label_types=it["label_types"], y=token_labels(offs, it["spans"]), nll=s_full, entropy=h_full,
                         nll_noctx=s_noctx, neg_dctx=s_full - s_noctx, neg_drep=s_full - s_rep, csr=s_full / np.maximum(s_noctx, 1e-6), neg_dq=s_full - s_noq,
                         replacement_source=it["replacement_source"]))
    gpu_s = time.time() - t_model
    peak = torch.cuda.max_memory_allocated() / 2**20 if a.device.startswith("cuda") else None
    metrics = evaluate(rows)
    y_all = np.concatenate([r["y"] for r in rows])
    summary = dict(pilot=True, n_answers=len(rows), n_answers_hallucinated=int(sum(r["y"].any() for r in rows)), n_tokens=int(len(y_all)),
                   n_tokens_hallucinated=int(y_all.sum()), n_forward_passes=n_pass, metrics=metrics,
                   descriptive=dict(mean_dctx_hallucinated=float(-np.concatenate([r["neg_dctx"] for r in rows])[y_all].mean()),
                                    mean_dctx_clean=float(-np.concatenate([r["neg_dctx"] for r in rows])[~y_all].mean()),
                                    share_dctx_negative_hallucinated=float((np.concatenate([r["neg_dctx"] for r in rows])[y_all] > 0).mean()),
                                    share_dctx_negative_clean=float((np.concatenate([r["neg_dctx"] for r in rows])[~y_all] > 0).mean())))
    (a.out / "metrics.json").write_text(json.dumps(summary, indent=1))
    with (a.out / "per_answer.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "generator", "hallucinated", "label_types", "n_tokens", "n_tokens_hallucinated", "replacement_source"]
                   + [f"{s}_{agg}" for s in SCORES for agg in ("max", "mean")])
        for r in rows:
            w.writerow([r["id"], r["generator"], int(r["y"].any()), ";".join(r["label_types"]), len(r["y"]), int(r["y"].sum()), r["replacement_source"]]
                       + [f"{getattr(np, agg)(r[s]):.6f}" for s in SCORES for agg in ("max", "mean")])
    np.savez_compressed(a.out / "tokens.npz", ids=np.array([r["id"] for r in rows]), lengths=np.array([len(r["y"]) for r in rows]),
                        y=y_all, **{s: np.concatenate([r[s] for r in rows]).astype(np.float32) for s in SCORES})
    prov = dict(pilot=True, script="research/ayl/pilot/context_ablation.py", commit=commit, code_dirty=dirty, started=started,
                finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), model=MODEL, model_revision=REVISION, dtype="bfloat16 weights, float32 log-softmax",
                dataset=dict(name="RAGTruth", licence="MIT", url=RAGTRUTH_URL, commit=RAGTRUTH_COMMIT,
                             sha256={f: sha256(a.data / f) for f in ("response.jsonl", "source_info.jsonl")}),
                sample=dict(split="test", task="QA", quality="good", n_per_class=N_PER_CLASS, seed=SEED, ids=[r["id"] for r in rows]),
                bootstrap=dict(n=N_BOOT, seed=SEED), seconds_model_load=t_model - t0, seconds_scoring=gpu_s, peak_gpu_mib=peak,
                prompt_tokens=dict(min=int(min(n_tok_prompt)), max=int(max(n_tok_prompt))),
                software=dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__),
                hardware=dict(device=torch.cuda.get_device_name(0) if a.device.startswith("cuda") else platform.processor(), platform=platform.platform()))
    (a.out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(json.dumps({s: {k: round(v["auroc"], 4) for k, v in m.items()} for s, m in metrics.items()}, indent=1))
    print("tokens", summary["n_tokens"], "hallucinated", summary["n_tokens_hallucinated"], "passes", n_pass, "scoring s", round(gpu_s, 1), "peak MiB", peak)


if __name__ == "__main__":
    main()
