"""The text scorer: the cached prefix and suffix passes give what one plain pass over the whole sequence
gives, for every operator, the mask hides what it should, and words follow the answer's whitespace.
Runs Qwen3-0.6B in float32 on the CPU when its weights are cached."""
import numpy as np
import pytest
import torch

from paper.study import text

ITEM = dict(id="t1", group="g", generator="x", y=1, other_a="Rome is in Italy. It has many old buildings.",
            prompt="Briefly answer the following question:\nWhere is Paris?\nBear in mind that your response should be strictly based on the "
                   "following 1 passages:\npassage 1: Paris is the capital of France. It lies on the Seine.\n\nIn case the passages do not "
                   "contain the necessary information to answer the question, please reply with: \"Unable to answer based on given passages.\"\noutput:",
            answer="Paris is in France, on the river Seine.", spans=[[12, 18]])


@pytest.fixture(scope="module")
def tm():
    try:
        m = text.TextModel("Qwen/Qwen3-0.6B", device="cpu", dtype=torch.float32)
    except OSError:
        pytest.skip("Qwen3-0.6B weights not cached")
    return m


def _item():
    m = text.RAGTRUTH_PROMPT.match(ITEM["prompt"])
    return dict(ITEM, a=list(m.span(3)), b=list(m.span(1)))


@torch.no_grad()
def _plain(tm, prefix, phide, suffix, shide, positions):
    ids = np.concatenate([prefix, suffix])
    am = np.concatenate([~phide, ~shide]).astype(np.int64)
    logits = tm.model(input_ids=torch.as_tensor(ids[None]), attention_mask=torch.as_tensor(am[None])).logits[0].float()
    lp = torch.log_softmax(logits, -1)
    p = len(prefix) - 1 + np.asarray(positions)
    return (-lp[torch.as_tensor(p), torch.as_tensor(suffix[np.asarray(positions)])]).numpy()


def test_words_and_labels(tm):
    _, in_a, in_b, ans, words = text.layout(tm, _item())
    assert [w["word"] for w in words] == "Paris is in France, on the river Seine.".split()
    assert [w["y"] for w in words] == [0, 0, 0, 1, 0, 0, 0, 0]
    assert in_a.sum() > 5 and in_b.sum() >= 3 and not (in_a & in_b).any()


@pytest.mark.parametrize("op", ["delete", "filler", "mask"])
def test_cached_passes_equal_plain_passes(tm, op):
    ids, in_a, in_b, ans, words = text.layout(tm, _item())
    w = words[5]
    for has_a, has_b in ((True, True), (False, True), (True, False), (False, False)):
        prefix, phide = text._prefix(ids, in_a, in_b, has_a, has_b, op)
        sufs = [text._suffix(ans, w["toks"], True, op), text._suffix(ans, w["toks"], False, op)]
        got = text.run_prefix_suffixes(tm, prefix, phide, [(s, h) for s, h, _ in sufs], batch=2)
        for (s, h, pos), g in zip(sufs, got, strict=True):
            ref = _plain(tm, prefix, phide, s, h, pos)
            assert np.allclose(g[pos], ref, atol=2e-3), (op, has_a, has_b)


def test_mask_hides_the_earlier_answer(tm):
    ids, in_a, in_b, ans, words = text.layout(tm, _item())
    w = words[6]
    prefix, phide = text._prefix(ids, in_a, in_b, True, True, "mask")
    s, h, pos = text._suffix(ans, w["toks"], False, "mask")
    s2 = s.copy()
    hidden = [i for i in np.where(h)[0] if i != w["toks"][0] - 1]
    s2[hidden] = s2[hidden][::-1]
    a, b = text.run_prefix_suffixes(tm, prefix, phide, [(s, h), (s2, h)], batch=2)
    assert np.allclose(a[pos], b[pos], atol=1e-4)
