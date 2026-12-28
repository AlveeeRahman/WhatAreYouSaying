"""Measures of one spoken answer, computed in memory from a waveform.

Every function takes a mono float array and its sample rate and returns numbers. Nothing is written anywhere.
Times are in seconds from the start of the array. The answer window starts when the question is shown.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import resample_poly

VAD_SR = 16000
HOP_S = 0.001
WIN_S = 0.010


@lru_cache(maxsize=1)
def _vad_model():
    import silero_vad

    return silero_vad.load_silero_vad()


def to_rate(x, sr, target):
    if sr == target:
        return np.asarray(x, dtype=np.float32)
    g = np.gcd(int(sr), int(target))
    return resample_poly(np.asarray(x, dtype=np.float64), target // g, sr // g).astype(np.float32)


def speech_regions(x, sr, threshold=0.5, min_speech_ms=60, min_silence_ms=120):
    """Voiced regions found by Silero VAD, as (start, end) pairs in seconds."""
    import torch
    from silero_vad import get_speech_timestamps

    y = to_rate(x, sr, VAD_SR)
    ts = get_speech_timestamps(
        torch.from_numpy(y),
        _vad_model(),
        sampling_rate=VAD_SR,
        threshold=threshold,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=0,
    )
    return [(t["start"] / VAD_SR, t["end"] / VAD_SR) for t in ts]


def energy_db(x, sr, win_s=WIN_S, hop_s=HOP_S):
    """Short-time energy in dB, one value per hop, centred on the hop's time."""
    x = np.asarray(x, dtype=np.float64)
    w = max(1, int(round(win_s * sr)))
    h = max(1, int(round(hop_s * sr)))
    if len(x) < w:
        return np.zeros(0), np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    starts = np.arange(0, len(x) - w + 1, h)
    e = (c[starts + w] - c[starts]) / w
    t = (starts + w / 2) / sr
    return t, 10 * np.log10(e + 1e-12)


def _floor_db(t, e, lo, hi):
    m = (t >= lo) & (t < hi)
    if m.sum() < 5:
        return float(np.percentile(e, 10)) if len(e) else -120.0
    return float(np.percentile(e[m], 50))


def refine_onset(x, sr, coarse, floor_from=0.0, rise_db=12.0, hold_s=0.015, search_before=0.25, search_after=0.10):
    """Move a coarse onset to the first point where energy rises rise_db above the noise floor and stays there."""
    t, e = energy_db(x, sr)
    if not len(t):
        return coarse
    floor = _floor_db(t, e, floor_from, max(floor_from + 0.02, coarse - 0.05))
    thr = floor + rise_db
    lo, hi = coarse - search_before, coarse + search_after
    idx = np.where((t >= lo) & (t <= hi))[0]
    hold = max(1, int(round(hold_s / HOP_S)))
    above = e > thr
    for i in idx:
        if above[i : i + hold].all():
            return float(t[i])
    return coarse


def refine_offset(x, sr, coarse, floor_from=0.0, rise_db=12.0, hold_s=0.015, search_before=0.10, search_after=0.25):
    """Move a coarse offset to the last point where energy stays rise_db above the noise floor."""
    t, e = energy_db(x, sr)
    if not len(t):
        return coarse
    floor = _floor_db(t, e, floor_from, floor_from + 0.2)
    thr = floor + rise_db
    idx = np.where((t >= coarse - search_before) & (t <= coarse + search_after))[0][::-1]
    hold = max(1, int(round(hold_s / HOP_S)))
    above = e > thr
    for i in idx:
        if i - hold + 1 >= 0 and above[i - hold + 1 : i + 1].all():
            return float(t[i] + WIN_S / 2)
    return coarse


def semitones(f0_hz, ref_hz=100.0):
    return 12.0 * np.log2(np.asarray(f0_hz, dtype=np.float64) / ref_hz)


def pitch(x, sr, start, end, fmin=60.0, fmax=500.0):
    """Median F0 of the voiced frames between start and end, in Hz, by pYIN. NaN when nothing is voiced."""
    import librosa

    a = np.asarray(x[int(start * sr) : int(end * sr)], dtype=np.float32)
    if len(a) < int(0.06 * sr):
        return float("nan"), 0.0
    f0, voiced, _ = librosa.pyin(a, fmin=fmin, fmax=fmax, sr=sr, frame_length=int(0.064 * sr) // 2 * 2, hop_length=int(0.005 * sr))
    f = f0[voiced & np.isfinite(f0)]
    if not len(f):
        return float("nan"), 0.0
    return float(np.median(f)), float(np.std(semitones(f)))


def loudness_db(x, sr, start, end):
    a = np.asarray(x[int(start * sr) : int(end * sr)], dtype=np.float64)
    if not len(a):
        return float("nan")
    return float(10 * np.log10(np.mean(a * a) + 1e-12))


@dataclass
class Answer:
    onset: float
    offset: float
    duration: float
    latency: float
    f0_hz: float
    f0_spread_st: float
    loudness_db: float
    regions: int
    filled_pause_candidates: int

    def as_dict(self):
        return asdict(self)


def measure_answer(x, sr, question_time=0.0, regions=None):
    """All measures of one answer. question_time is when the question appeared, in seconds into x.

    Returns None when no voice follows the question.
    """
    regs = [r for r in (regions if regions is not None else speech_regions(x, sr)) if r[1] > question_time]
    if not regs:
        return None
    on = refine_onset(x, sr, max(regs[0][0], question_time), floor_from=question_time)
    on = max(on, question_time)
    off = refine_offset(x, sr, regs[-1][1], floor_from=question_time)
    main = max(regs, key=lambda r: r[1] - r[0])
    fp = 0
    for r in regs:
        if r is main or r[1] - r[0] < 0.15:
            continue
        f0, spread = pitch(x, sr, r[0], r[1])
        if f0 == f0 and spread < 1.0:
            fp += 1
    f0, spread = pitch(x, sr, main[0], main[1])
    return Answer(
        onset=on,
        offset=off,
        duration=off - on,
        latency=on - question_time,
        f0_hz=f0,
        f0_spread_st=spread,
        loudness_db=loudness_db(x, sr, on, off),
        regions=len(regs),
        filled_pause_candidates=fp,
    )
