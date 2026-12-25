"""RQ2: the three-source game on RAG answers (paper/design.md, section 6).

A is the passages (RAGTruth) or the knowledge (HaluEval), B the question, C the answer's own earlier
tokens. The answer is fixed and scored under teacher forcing by an open model through its chat
template, with a float32 log-softmax over the full vocabulary.

Operators (as for speech): delete removes a source's tokens, filler replaces each with FILLER (a single
space), mask hides them from attention with positions kept (for C, the hidden position that predicts the
word's first token reads FILLER as its own input). "other" replaces A by another item's passages and
deletes B and C. The prompt is cut at token boundaries: a token belongs to a source when its characters
overlap the source's characters.

The prompt prefix of each coalition is run once and its key-value cache is reused for every word's
suffix, which holds the answer (C present) or only the word (C absent, delete), so a word costs a short
pass. The last prompt token is part of the suffix, so every scored token is predicted inside the suffix.

Units are words (whitespace-separated, tokens grouped by character offsets). RAGTruth labels a word
hallucinated when its characters overlap an annotated span. Words are sampled without looking at the
labels: up to K_WORDS per answer by a seeded draw.

Usage: python -m paper.study.text data <dataset> <split>
       python -m paper.study.text score <dataset> <split> <model id> [--batch 8] [--limit N]
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import time
import zlib

import numpy as np
import torch

from paper.study import game
from paper.study.common import CACHE, RESULTS, REVISIONS, SEEDS, code_state, provenance, write_json

TEXT = CACHE / "text"
FILLER = 220
K_WORDS = 40
VARIANTS = {"primary": "delete", "filler": "filler", "mask": "mask", "other": "other"}
RAGTRUTH_PROMPT = re.compile(r'^Briefly answer the following question:\n(.*?)\n'
                             r'Bear in mind that your response should be strictly based on the following (\w+) passages:\n(.*)'
                             r'\n\nIn case the passages do not contain the necessary information to answer the question, please reply with: '
                             r'"Unable to answer based on given passages."\noutput:$', re.S)
HALUEVAL_PROMPT = "Answer the question using the knowledge.\nKnowledge: {knowledge}\nQuestion: {question}"
SIZES = {("ragtruth", "dev"): 100, ("ragtruth", "test"): 160, ("halueval", "dev"): 300, ("halueval", "test"): 1000}


def _crc(s: str) -> int:
    return zlib.crc32(s.encode())


def items(dataset: str, split: str) -> list[dict]:
    """Answers with the prompt, the character spans of A and B in it, the answer text and its labels.
    RAGTruth: QA answers of quality "good", dev from its train part and test from its test part, as many
    hallucinated as clean answers (all hallucinated test answers). HaluEval QA: questions split in two by a
    seeded permutation, each question giving its right and its hallucinated answer."""
    rng = np.random.default_rng([SEEDS["sample"], _crc(dataset), _crc(split)])
    out = []
    if dataset == "ragtruth":
        resp = [json.loads(line) for line in (TEXT / "ragtruth/response.jsonl").open()]
        src = {s["source_id"]: s for s in (json.loads(line) for line in (TEXT / "ragtruth/source_info.jsonl").open())}
        part = "train" if split == "dev" else "test"
        qa = sorted([r for r in resp if r["split"] == part and src[r["source_id"]]["task_type"] == "QA" and r["quality"] == "good"],
                    key=lambda r: int(r["id"]))
        n = SIZES[(dataset, split)]
        pos, neg = [r for r in qa if r["labels"]], [r for r in qa if not r["labels"]]
        pick = [pos[i] for i in sorted(rng.choice(len(pos), min(n, len(pos)), replace=False))]
        pick += [neg[i] for i in sorted(rng.choice(len(neg), len(pick), replace=False))]
        sources = sorted({r["source_id"] for r in qa}, key=int)
        for r in pick:
            s = src[r["source_id"]]
            m = RAGTRUTH_PROMPT.match(s["prompt"])
            assert m and m.group(1) == s["source_info"]["question"], r["id"]
            others = [x for x in sources if x != r["source_id"]]
            other = RAGTRUTH_PROMPT.match(src[others[int(rng.integers(len(others)))]]["prompt"])
            out.append(dict(id=f"rt{r['id']}", group=r["source_id"], generator=r["model"], prompt=s["prompt"], a=list(m.span(3)), b=list(m.span(1)),
                            other_a=other.group(3), answer=r["response"], spans=[[x["start"], x["end"]] for x in r["labels"]], y=int(bool(r["labels"]))))
    elif dataset == "halueval":
        rows = [json.loads(line) for line in (TEXT / "halueval/qa_data.json").open()]
        order = np.random.default_rng([SEEDS["split"], _crc(dataset)]).permutation(len(rows))
        half = len(rows) // 2
        idx = order[:half] if split == "dev" else order[half:]
        idx = sorted(int(i) for i in rng.choice(idx, SIZES[(dataset, split)], replace=False))
        for i in idx:
            r = rows[i]
            prompt = HALUEVAL_PROMPT.format(**r)
            a0 = prompt.index(r["knowledge"])
            b0 = prompt.index("Question: ") + len("Question: ")
            j = int(rng.integers(len(rows)))
            other = rows[j if j != i else (j + 1) % len(rows)]["knowledge"]
            for kind, y in (("right_answer", 0), ("hallucinated_answer", 1)):
                out.append(dict(id=f"he{i}_{y}", group=str(i), generator="halueval", prompt=prompt, a=[a0, a0 + len(r["knowledge"])],
                                b=[b0, b0 + len(r["question"])], other_a=other, answer=r[kind], spans=[[0, len(r[kind])]] if y else [], y=y))
    else:
        raise ValueError(dataset)
    return out


class TextModel:
    def __init__(self, model_id: str, device: str = "cuda", dtype=torch.bfloat16):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id, self.device = model_id, device
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=REVISIONS.get(model_id))
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=REVISIONS.get(model_id), dtype=dtype,
                                                          attn_implementation="eager").to(device).eval()
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def chat(self, prompt: str) -> str:
        kw = {"enable_thinking": False} if "qwen" in self.model_id.lower() else {}
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, **kw)

    def encode(self, text: str):
        e = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return np.asarray(e["input_ids"], np.int64), np.asarray(e["offset_mapping"], np.int64)


def layout(tm: TextModel, item: dict, other: bool = False):
    """Token ids of the chat prompt and of the answer, the prompt token flags of A and B, and the answer's
    words as lists of answer token indices with their character spans."""
    prompt = item["prompt"]
    a, b = list(item["a"]), list(item["b"])
    if other:
        prompt = prompt[:a[0]] + item["other_a"] + prompt[a[1]:]
        shift = len(item["other_a"]) - (a[1] - a[0])
        a = [a[0], a[0] + len(item["other_a"])]
        b = [b[0] + shift, b[1] + shift] if b[0] >= item["a"][1] else b
    chat = tm.chat(prompt)
    start = chat.index(prompt)
    ids, off = tm.encode(chat)
    in_a = (off[:, 0] < start + a[1]) & (off[:, 1] > start + a[0])
    in_b = (off[:, 0] < start + b[1]) & (off[:, 1] > start + b[0])
    ans, aoff = tm.encode(item["answer"])
    text = item["answer"]
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    words = [dict(toks=[], s=a_, e=b_) for a_, b_ in spans]
    for k, (s0, e0) in enumerate(aoff):
        first = next((i for i in range(int(s0), int(e0)) if not text[i].isspace()), None)
        if first is None:
            continue
        wi = next(i for i, (a_, b_) in enumerate(spans) if a_ <= first < b_)
        words[wi]["toks"].append(k)
    words = [w for w in words if w["toks"] and w["toks"] == list(range(w["toks"][0], w["toks"][-1] + 1))]
    for w in words:
        w["word"] = text[w["s"]:w["e"]]
        w["y"] = int(any(w["s"] < e and s < w["e"] for s, e in item["spans"]))
    return ids, in_a, in_b, ans, words


def _prefix(ids, in_a, in_b, has_a, has_b, op):
    """The prompt with A and B present or taken away, and its hidden flags."""
    tok, hide, keep = ids.copy(), np.zeros(len(ids), bool), np.ones(len(ids), bool)
    for present, flag in ((has_a, in_a), (has_b, in_b)):
        if present:
            continue
        if op == "delete":
            keep &= ~flag
        elif op == "filler":
            tok[flag] = FILLER
        elif op == "mask":
            hide |= flag
        else:
            raise ValueError(op)
    return tok[keep], hide[keep]


def _suffix(ans, toks, has_c, op):
    """The answer part after the prompt for one word: the whole answer with C present, else the word with
    the earlier answer tokens taken away. Returns ids, hidden flags and the indices (into the suffix) of
    the word's tokens."""
    f, last = toks[0], toks[-1]
    if has_c:
        return ans.copy(), np.zeros(len(ans), bool), np.arange(len(ans))
    if op in ("delete", "other"):
        return ans[f:last + 1].copy(), np.zeros(last + 1 - f, bool), np.arange(last + 1 - f)
    s, h = ans[:last + 1].copy(), np.zeros(last + 1, bool)
    if op == "filler":
        s[:f] = FILLER
    elif op == "mask":
        h[:f] = True
        if f > 0:
            s[f - 1] = FILLER
    return s, h, np.arange(f, last + 1)


@torch.no_grad()
def run_prefix_suffixes(tm: TextModel, prefix, phide, suffixes, batch=8, entropy=False):
    """Surprisal (and entropy) at every suffix position after one shared prefix. suffixes: (ids, hide)
    pairs. The prefix's last token is moved to the front of every suffix, so position j of a suffix
    predicts its token j."""
    dev = tm.device
    p_ids, p_last = prefix[:-1], prefix[-1]
    p_hide, last_hide = phide[:-1], phide[-1]
    pam = torch.as_tensor((~p_hide).astype(np.int64)[None], device=dev)
    out = tm.model(input_ids=torch.as_tensor(p_ids[None], device=dev), attention_mask=pam, use_cache=True)
    cache = out.past_key_values
    res = [None] * len(suffixes)
    order = sorted(range(len(suffixes)), key=lambda i: len(suffixes[i][0]))
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        L = max(len(suffixes[i][0]) for i in idx) + 1
        ids = torch.full((len(idx), L), tm.pad, dtype=torch.long, device=dev)
        am = torch.ones((len(idx), len(p_ids) + L), dtype=torch.long, device=dev)
        am[:, :len(p_ids)] = pam
        for r, i in enumerate(idx):
            sid, sh = suffixes[i]
            ids[r, 0] = int(p_last)
            ids[r, 1:1 + len(sid)] = torch.as_tensor(sid, device=dev)
            am[r, len(p_ids)] = int(not last_hide)
            am[r, len(p_ids) + 1:len(p_ids) + 1 + len(sid)] = torch.as_tensor((~sh).astype(np.int64), device=dev)
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(len(idx))
        logits = tm.model(input_ids=ids, attention_mask=am, past_key_values=c, use_cache=True).logits
        for r, i in enumerate(idx):
            sid = suffixes[i][0]
            lp = torch.log_softmax(logits[r, :len(sid)].float(), -1)
            tgt = torch.as_tensor(sid, device=dev)
            sv = (-lp[torch.arange(len(sid), device=dev), tgt]).cpu().numpy()
            if not np.isfinite(sv).all():
                raise FloatingPointError("non-finite surprisal")
            res[i] = (sv, (-(lp.exp() * lp).sum(-1)).cpu().numpy()) if entropy else sv
    return res


def score_item(tm: TextModel, item: dict, batch=8):
    """S[variant][coalition] for the sampled words of one answer, the entropy and the word metadata."""
    ids, in_a, in_b, ans, words = layout(tm, item)
    lay_other = layout(tm, item, other=True)
    rng = np.random.default_rng([SEEDS["sample"], _crc(item["id"])])
    chosen = sorted(rng.permutation(len(words))[:K_WORDS].tolist())
    S = {v: {} for v in VARIANTS}
    ent = None
    for v, op in VARIANTS.items():
        for has_a in (True, False):
            for has_b in (True, False):
                if op == "other":
                    pid, pa, pb = (ids, in_a, in_b) if has_a else lay_other[:3]
                    prefix, phide = _prefix(pid, pa, pb, True, has_b, "delete")
                else:
                    prefix, phide = _prefix(ids, in_a, in_b, has_a, has_b, op)
                sufs = [_suffix(ans, words[0]["toks"], True, op)]
                for j in chosen:
                    sufs.append(_suffix(ans, words[j]["toks"], False, op))
                res = run_prefix_suffixes(tm, prefix, phide, [(s, h) for s, h, _ in sufs], batch=batch,
                                          entropy=(v == "primary" and has_a and has_b))
                full = res[0][0] if isinstance(res[0], tuple) else res[0]
                if isinstance(res[0], tuple):
                    ent = res[0][1]
                for n, j in enumerate(chosen):
                    t = np.asarray(words[j]["toks"])
                    coal_c = frozenset(x for x, p in (("A", has_a), ("B", has_b), ("C", True)) if p)
                    coal_n = coal_c - {"C"}
                    S[v][coal_c] = S[v].get(coal_c, {})
                    S[v][coal_c][j] = float(full[t].sum())
                    alone = res[1 + n][0] if isinstance(res[1 + n], tuple) else res[1 + n]
                    S[v][coal_n] = S[v].get(coal_n, {})
                    S[v][coal_n][j] = float(alone[sufs[1 + n][2]].sum())
    rows = []
    for j in chosen:
        w = words[j]
        row = dict(item=item["id"], group=item["group"], generator=item["generator"], y_answer=item["y"], word_index=j, n_words=len(words),
                   word=w["word"], y=w["y"], n_tokens=len(w["toks"]), entropy=float(np.mean(ent[np.asarray(w["toks"])])))
        for v in VARIANTS:
            for coal in game.COALITIONS:
                row[f"S_{v}_{game.name(coal)}"] = S[v][coal][j]
        rows.append(row)
    return rows


def run(dataset, split, model_id, batch=8, limit=None):
    import pandas as pd

    state = code_state()
    name = model_id.split("/")[-1]
    tm = TextModel(model_id)
    its = items(dataset, split)[:limit]
    rows, t_all = [], time.time()
    for n, it in enumerate(its):
        t0 = time.time()
        rows += score_item(tm, it, batch=batch)
        print(f"{name} {dataset} {split} {n + 1}/{len(its)} {it['id']} {time.time() - t0:5.1f} s", flush=True)
    base = RESULTS / "rq2" / split
    base.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(base / f"scores__{dataset}__{name}.csv.gz", index=False, float_format="%.6g")
    inputs = {"ragtruth_response": str(TEXT / "ragtruth/response.jsonl"), "ragtruth_source_info": str(TEXT / "ragtruth/source_info.jsonl")} \
        if dataset == "ragtruth" else {"halueval_qa": str(TEXT / "halueval/qa_data.json")}
    provenance(base / f"provenance__{dataset}__{name}__scores.json", state, inputs=inputs, seeds={k: SEEDS[k] for k in ("split", "sample")},
               models={model_id: REVISIONS[model_id]},
               extra=dict(step="rq2 scores", dataset=dataset, split=split, n_items=len(its), k_words=K_WORDS, variants=VARIANTS, filler=FILLER,
                          batch=batch, limit=limit, dtype="bfloat16 weights, float32 log-softmax", wall_seconds=time.time() - t_all,
                          dataset_commit=(TEXT / dataset / "COMMIT").read_text().strip(), licence=(TEXT / dataset / "LICENSE").read_text().splitlines()[0]))


def data(dataset, split):
    """The chosen items (ids, labels, groups) as a committed list, so the selection can be checked."""
    its = items(dataset, split)
    write_json(RESULTS / "rq2" / split / f"items__{dataset}.json",
               [dict(id=i["id"], group=i["group"], generator=i["generator"], y=i["y"], n_spans=len(i["spans"])) for i in its])
    print(dataset, split, len(its), "answers,", sum(i["y"] for i in its), "hallucinated")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["data", "score"])
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("model", nargs="?")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    data(a.dataset, a.split) if a.what == "data" else run(a.dataset, a.split, a.model, a.batch, a.limit)
