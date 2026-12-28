import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/ayl"))

import synth

from ayl import measure as m

pytest.importorskip("silero_vad")
SR = 16000


def test_onset_and_pitch_of_a_vowel():
    rng = np.random.default_rng(1)
    v = synth.vowel(150.0, 0.4, SR)
    x = synth.place([(1.2, v)], 3.0, SR, 30, rng)
    a = m.measure_answer(x, SR, question_time=0.5)
    assert a is not None
    assert abs(a.latency - 0.7) < 0.010
    assert abs(1200 * np.log2(a.f0_hz / 150.0)) < 30
    assert a.regions == 1


def test_silence_gives_no_answer():
    rng = np.random.default_rng(2)
    x = synth.place([], 2.0, SR, 30, rng) + 1e-4 * rng.standard_normal(2 * SR).astype(np.float32)
    assert m.measure_answer(x, SR, question_time=0.2) is None


def test_voice_before_the_question_is_ignored():
    rng = np.random.default_rng(3)
    x = synth.place([(0.2, synth.vowel(120.0, 0.3, SR)), (1.5, synth.vowel(120.0, 0.3, SR))], 3.0, SR, 30, rng)
    a = m.measure_answer(x, SR, question_time=1.0)
    assert abs(a.latency - 0.5) < 0.010


def test_filled_pause_candidate():
    rng = np.random.default_rng(4)
    um = synth.vowel(110.0, 0.35, SR, formants=((600, 90), (1100, 100), (2500, 140)))
    x = synth.place([(0.6, um), (1.4, synth.vowel(160.0, 0.45, SR, vibrato_cents=60))], 3.0, SR, 30, rng)
    a = m.measure_answer(x, SR, question_time=0.3)
    assert a.filled_pause_candidates == 1


def test_semitones():
    assert m.semitones(200.0) == pytest.approx(12.0)


def test_unvoiced_region_is_not_a_filled_pause():
    rng = np.random.default_rng(5)
    burst = rng.standard_normal(int(0.3 * SR)) * 0.05
    x = synth.place([(0.6, burst), (1.4, synth.vowel(160.0, 0.45, SR))], 3.0, SR, 30, rng)
    a = m.measure_answer(x, SR, question_time=0.3, regions=[(0.6, 0.9), (1.4, 1.85)])
    assert a.filled_pause_candidates == 0
