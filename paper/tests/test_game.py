"""The three-source game: delete matches WAYS 1.0.0's word sources, the Shapley values obey their axioms,
the mask hides what it should, and the scorer agrees with the backend's."""
import itertools

import numpy as np
import pytest

from paper.study import game
from ways.backends.base import Transcript
from ways.sources import without_prompt, word_alone

EOT = 50257


def _tr():
    ids = np.array([50361, 11, 12, 13, 50258, 50259, 50359, 50364, 100, 101, 102, 103, 104, 50400, EOT], np.int64)
    n = 4
    keep = np.array([i - 1 for i in range(n + 1, len(ids)) if ids[i] < EOT], np.int64)
    tr = Transcript(ids=ids, keep=keep, pieces=[" a", " b", "c", " d", " e"], text="a bc d e", n_prompt=n)
    tr.group_words()
    return tr


def test_delete_is_word_sources_of_1_0_0():
    tr = _tr()
    for w in tr.words:
        seq, pos, hide = game.coalition_input(tr.ids, tr.keep, tr.n_prompt, w["toks"], True, False, "delete")
        s2, p2 = word_alone(tr, w["toks"])
        assert np.array_equal(seq, s2) and np.array_equal(pos, p2) and not hide.any()
    seq, pos, _ = game.coalition_input(tr.ids, tr.keep, tr.n_prompt, list(range(len(tr.keep))), False, True, "delete")
    s2, p2 = without_prompt(tr)
    assert np.array_equal(seq, s2) and np.array_equal(pos, p2)


def test_filler_and_mask_keep_positions_and_mask_hides_the_spans():
    tr = _tr()
    w = tr.words[2]
    full, fpos, _ = game.coalition_input(tr.ids, tr.keep, tr.n_prompt, w["toks"], True, True, "delete")
    for op in ("filler", "mask"):
        seq, pos, hide = game.coalition_input(tr.ids, tr.keep, tr.n_prompt, w["toks"], False, False, op)
        assert np.array_equal(pos, fpos) and len(seq) == fpos[-1] + 2
    seq, pos, hide = game.coalition_input(tr.ids, tr.keep, tr.n_prompt, w["toks"], False, False, "mask")
    c, a = int(tr.keep[0]) + 1, int(tr.keep[w["toks"][0]]) + 1
    assert hide[:tr.n_prompt].all() and hide[c:a].all() and not hide[a:].any() and seq[a - 1] == game.FILLER
    seq, _, _ = game.coalition_input(tr.ids, tr.keep, tr.n_prompt, w["toks"], False, False, "filler")
    assert seq[0] == 50361 and (seq[1:tr.n_prompt] == game.FILLER).all() and (seq[c:a] == game.FILLER).all()


def test_shapley_axioms():
    rng = np.random.default_rng(0)
    S = {T: float(rng.normal(5, 2)) for T in game.COALITIONS}
    out = game.shapley(S)
    assert abs(sum(out[f"phi_{i}"] for i in game.SOURCES) - out["total"]) < 1e-9
    assert out["total"] == pytest.approx(S[frozenset()] - S[game.FULL])
    null = {T: S[T - {"B"}] for T in game.COALITIONS}
    o2 = game.shapley(null)
    assert abs(o2["phi_B"]) < 1e-12 and abs(o2["I_AB"]) < 1e-12 and abs(o2["I_BC"]) < 1e-12
    add = {T: 10.0 - sum({"A": 1.0, "B": 2.0, "C": 4.0}[i] for i in T) for T in game.COALITIONS}
    o3 = game.shapley(add)
    assert o3["phi_A"] == pytest.approx(1.0) and o3["phi_C"] == pytest.approx(4.0)
    assert all(abs(o3[f"I_{i}{j}"]) < 1e-12 for i, j in itertools.combinations(game.SOURCES, 2))
    assert o3["d_C"] == pytest.approx(4.0)


def _tiny():
    from ways import load_backend

    try:
        return load_backend("hf-whisper", "openai/whisper-tiny", revision="169d4a4341b33bc18d8881c4b69c2e104e1cc0af", device="cpu")
    except OSError:
        pytest.skip("whisper-tiny weights not cached")


def test_scorer_matches_the_backend_and_the_mask_hides_tokens():
    import torch

    be = _tiny()
    torch.manual_seed(0)
    enc = be.encode(features=torch.randn(1, 80, 3000) * 0.1)
    tr = be._sequence(np.array([50361, 286, 1101, 257], np.int64), np.array([50258, 50259, 50359, 50364, 383, 3797, 318, 257, 1332, 13, 50414, EOT]),
                      "x", "model")
    items = [game.coalition_input(tr.ids, tr.keep, tr.n_prompt, w["toks"], hb, hc, "delete") for w in tr.words for hb in (0, 1) for hc in (0, 1)]
    ours = game.score(be.model, enc, items, be.eot)
    ref = be.score_sequences(enc, [i[0] for i in items], [i[1] for i in items])
    assert max(float(np.max(np.abs(a - b))) for a, b in zip(ours, ref, strict=True)) < 1e-3
    w = tr.words[-1]
    seq, pos, hide = game.coalition_input(tr.ids, tr.keep, tr.n_prompt, w["toks"], False, False, "mask")
    other = seq.copy()
    span = np.where(hide)[0]
    a = int(tr.keep[w["toks"][0]]) + 1
    other[[i for i in span if i != a - 1]] = 400
    s1, s2 = game.score(be.model, enc, [(seq, pos, hide), (other, pos, hide)], be.eot)
    assert np.allclose(s1, s2, atol=1e-5)
    s3 = game.score(be.model, enc, [(seq, pos, np.zeros_like(hide))], be.eot)[0]
    assert not np.allclose(s1, s3, atol=1e-3)
