import numpy as np

from ayl import cit
from ayl.measure import Answer


def session(rng, items, rounds, probe=None, shift=0.0):
    trials = []
    for it in cit.schedule(items, rounds, int(rng.integers(1 << 30))):
        lat = float(np.exp(rng.normal(np.log(0.8), 0.25))) + (shift if it == probe else 0.0)
        a = Answer(onset=lat, offset=lat + 0.35, duration=float(rng.normal(0.35, 0.04)), latency=lat, f0_hz=float(140 * 2 ** (rng.normal(0, 0.5) / 12)),
                   f0_spread_st=0.5, loudness_db=float(rng.normal(-25, 1.5)), regions=1, filled_pause_candidates=0)
        trials.append(cit.from_answer(it, a))
    return trials


ITEMS = ["one", "two", "three", "four", "five", "six"]


def test_schedule_is_balanced_and_seeded():
    s = cit.schedule(ITEMS, 5, 7)
    assert len(s) == 30 and all(s.count(i) == 5 for i in ITEMS)
    assert s == cit.schedule(ITEMS, 5, 7)
    assert all(s[k] != s[k + 1] for k in range(5, 29, 6))


def test_planted_latency_is_found():
    rng = np.random.default_rng(0)
    r = cit.compare(session(rng, ITEMS, 20, probe="three", shift=0.25), "three", boot=500, perm=500)
    p = r.primary()
    assert p.ci[0] > 0 and p.p_one_sided < 0.01
    assert cit.rank_items(session(np.random.default_rng(0), ITEMS, 20, probe="three", shift=0.25))[0][0] == "three"


def test_false_alarm_rate_under_no_effect():
    rng = np.random.default_rng(1)
    hits = sum(cit.compare(session(rng, ITEMS, 10), "two", boot=0, perm=200).primary().p_one_sided < 0.05 for _ in range(120))
    assert hits / 120 < 0.10


def test_exclusions():
    t = cit.from_answer("one", None)
    assert t.excluded
    a = Answer(0.05, 0.4, 0.35, 0.05, 140.0, 0.5, -25.0, 1, 0)
    assert cit.from_answer("one", a).excluded


def test_description_never_gives_a_verdict():
    rng = np.random.default_rng(2)
    text = cit.describe(cit.compare(session(rng, ITEMS, 10, probe="one", shift=0.2), "one", boot=200, perm=200)).lower()
    assert "not a finding that anyone lied" in text
    for w in ("is lying", "was lying", "liar", "deceptive", "truthful", "guilty"):
        assert w not in text
    assert "base rates" in text


def test_base_rate():
    assert abs(cit.base_rate(0.7, 0.7, 0.1) - 0.2059) < 1e-3
