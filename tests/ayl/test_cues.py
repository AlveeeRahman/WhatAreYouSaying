import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/ayl"))

from cues import BIT, CUES, FRAME, SHAM, SR, CueSynth, runs, silent_frames


def speechlike(seconds, seed=0, gaps=(1.0, 2.6, 4.1, 5.9, 7.7, 9.3)):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 120 + 20 * np.sin(2 * np.pi * 0.7 * t)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * ph) / k for k in range(1, 12)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t) ** 2)
    for g in gaps:
        x[int(g * SR) : int((g + 0.12) * SR)] = 0.0
    return (0.3 * x / np.abs(x).max() + 1e-4 * rng.standard_normal(len(t))).astype(np.float32)


def test_shapes_and_determinism():
    cs = CueSynth()
    src = speechlike(11.2)
    a = cs.make(src, np.random.default_rng([3, 1]))
    b = cs.make(src, np.random.default_rng([3, 1]))
    assert a[0].shape == (cs.n,) and a[1].shape == (cs.nf, len(CUES)) and a[2].shape == a[1].shape
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    assert np.isfinite(a[0]).all() and np.abs(a[0]).max() <= 1.0


def test_inserted_pause_is_labelled_with_its_length():
    cs = CueSynth()
    x = speechlike(11.2)
    lab = np.zeros(len(x), np.uint8)
    rng = np.random.default_rng(5)
    y, ly, ev = cs.insert_pause(x, lab, rng)
    assert ev is not None
    d = ev.end - ev.start
    assert abs((len(y) - len(x)) - d) <= 2 * 160
    o = max(0, min(ev.start - 4000, len(y) - cs.n))
    w = y[o : o + cs.n]
    target, ignore, _ = cs.frame_labels(w, ly[o : o + cs.n])
    on = [(a, b) for a, b in runs(target[:, 0] > 0)]
    assert any(abs((b - a) * FRAME - d) <= 6 * FRAME for a, b in on)


@pytest.mark.parametrize("kind", ["sham_splice", "sham_pitch", "sham_rate"])
def test_sham_edits_carry_no_cue_label(kind):
    cs = CueSynth()
    x = speechlike(11.2)
    lab = np.zeros(len(x), np.uint8)
    rng = np.random.default_rng(7)
    fn = {"sham_splice": lambda: cs.insert_pause(x, lab, rng, sham=True), "sham_pitch": lambda: cs.pitch_up(x, lab, rng, sham=True),
          "sham_rate": lambda: cs.rate(x, lab, rng, sham=True)}[kind]
    y, ly, ev = fn()
    assert ev is not None and ev.kind == kind
    assert (ly & SHAM).any()
    for c in CUES:
        assert not (ly & BIT[c]).any()
    if kind != "sham_splice":
        assert abs(len(y) - len(x)) <= 2 * 160


def test_planted_regions_get_their_label():
    cs = CueSynth()
    x = speechlike(11.2)
    rng = np.random.default_rng(11)
    for fn, c in [(cs.pitch_up, "pitch_up"), (cs.louder, "louder")]:
        lab = np.zeros(len(x), np.uint8)
        y, ly, ev = fn(x, lab, rng)
        assert ev is not None
        assert ((ly[ev.start : ev.end] & BIT[c]) != 0).all()
    lab = np.zeros(len(x), np.uint8)
    y, ly, ev = cs.rate(x, lab, rng)
    assert ev.kind in ("rate_slow", "rate_fast")
    assert ((ly[ev.start : ev.end] & BIT[ev.kind]) != 0).mean() > 0.95


def test_silence_detection_finds_the_gaps():
    x = speechlike(11.2)
    sil = silent_frames(x)
    found = [a * FRAME / SR for a, b in runs(sil) if b - a >= 3]
    for g in (1.0, 2.6, 4.1):
        assert any(abs(f - g) < 0.06 for f in found)


@pytest.mark.parametrize("sham", [False, True])
def test_matched_pitch_processes_the_whole_signal(sham):
    cs = CueSynth(matched=True)
    x = speechlike(11.2)
    lab = np.zeros(len(x), np.uint8)
    y, ly, ev = cs.pitch_up_matched(x, lab, np.random.default_rng(13), sham=sham)
    assert ev is not None and len(y) == len(x)
    outside = np.ones(len(x), bool)
    outside[ev.start : ev.end] = False
    assert np.abs(y - x)[outside].mean() > 1e-3
    assert ((ly & BIT["pitch_up"]) != 0).any() != sham
    assert ((ly & SHAM) != 0).any() == sham


@pytest.mark.parametrize("sham", [False, True])
def test_matched_rate_labels_the_region(sham):
    cs = CueSynth(matched=True)
    x = speechlike(11.2)
    lab = np.zeros(len(x), np.uint8)
    y, ly, ev = cs.rate_matched(x, lab, np.random.default_rng(17), sham=sham, rt=0.8)
    assert ev is not None and len(y) == len(ly)
    bit = SHAM if sham else BIT["rate_slow"]
    inside = (ly[ev.start + 400 : ev.end - 400] & bit) != 0
    assert inside.mean() > 0.95
    if sham:
        assert abs(len(y) - len(x)) < 0.02 * len(x)
    else:
        assert len(y) > len(x)
