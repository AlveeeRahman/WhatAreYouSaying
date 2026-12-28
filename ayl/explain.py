"""Explanations of a within-person difference, by erasure and by editing the voice.

Two questions are answered. Which answers carry the difference: each answer is left out in turn and the change in
the standardised difference is reported. What in the voice carries it: every answer is edited (timing set to the
speaker's median, pitch moved to the speaker's median, noise added), measured again, and the difference recomputed.
An edit that removes a difference shows that the difference lived in what the edit changed.
All audio stays in memory.
"""

from dataclasses import dataclass

import numpy as np

from ayl import cit
from ayl.measure import measure_answer, semitones


@dataclass
class Clip:
    item: str
    audio: np.ndarray
    sr: int
    question_time: float


def measure_all(clips):
    return [cit.from_answer(c.item, measure_answer(c.audio, c.sr, c.question_time)) for c in clips]


def influence(trials, item):
    """Change in the primary difference when each answer is left out, largest first."""
    base = cit.compare(trials, item, boot=0, perm=0).primary().d
    rows = []
    for k, t in enumerate(trials):
        if t.excluded:
            continue
        rest = trials[:k] + trials[k + 1 :]
        rows.append((k, t.item, base - cit.compare(rest, item, boot=0, perm=0).primary().d))
    return sorted(rows, key=lambda r: -abs(r[2]))


def reset_timing(clip, latency, target):
    """Move the answer so that its voice starts target seconds after the question."""
    shift = int(round((target - latency) * clip.sr))
    y = np.roll(clip.audio, shift)
    if shift > 0:
        y[:shift] = clip.audio[:shift]
    elif shift < 0:
        y[shift:] = clip.audio[shift:]
    return Clip(clip.item, y, clip.sr, clip.question_time)


def move_pitch(clip, f0, target_f0):
    """Shift the whole answer in pitch so that its median F0 becomes target_f0."""
    import librosa

    if not (f0 and f0 == f0 and target_f0 == target_f0):
        return clip
    steps = float(semitones(target_f0, f0))
    y = librosa.effects.pitch_shift(clip.audio.astype(np.float32), sr=clip.sr, n_steps=steps)
    return Clip(clip.item, y.astype(np.float32), clip.sr, clip.question_time)


def add_noise(clip, snr_db, rng):
    x = clip.audio.astype(np.float64)
    lev = np.sqrt(np.mean(x[np.abs(x) > 0.1 * np.max(np.abs(x))] ** 2)) if np.any(x) else 0.0
    n = rng.standard_normal(len(x)) * lev * 10 ** (-snr_db / 20)
    return Clip(clip.item, (x + n).astype(np.float32), clip.sr, clip.question_time)


def edited(clips, trials, edit, rng=None):
    ok = [t for t in trials if not t.excluded]
    med_lat = float(np.median([t.latency for t in ok]))
    f0s = [t.f0_hz for t in ok if t.f0_hz and t.f0_hz == t.f0_hz]
    med_f0 = float(np.median(f0s)) if f0s else float("nan")
    out = []
    for c, t in zip(clips, trials, strict=True):
        if t.excluded:
            out.append(c)
        elif edit == "timing":
            out.append(reset_timing(c, t.latency, med_lat))
        elif edit == "pitch":
            out.append(move_pitch(c, t.f0_hz, med_f0))
        elif edit == "noise":
            out.append(add_noise(c, 20.0, rng or np.random.default_rng(0)))
        else:
            raise ValueError(edit)
    return out


def _scale(trials, item):
    ok, vals = cit._values(trials)
    lab = np.array([t.item == item for t in ok])
    return {m: float(np.nanstd(v[~lab], ddof=1)) for m, v in vals.items()}


def _shift(trials, item, scale):
    return {x.measure: (x.mean_item - x.mean_others) / scale[x.measure] if scale[x.measure] > 0 else float("nan")
            for x in cit.compare(trials, item, boot=0, perm=0).differences}


def explain(clips, item, edits=("timing", "pitch", "noise"), seed=0):
    """The difference for each measure before and after each edit, and the answers that carry the primary difference.

    Differences after an edit are divided by the spread of the matched answers before the edit, so that an edit
    which makes every answer alike shows a difference near zero instead of dividing by a spread near zero.
    """
    trials = measure_all(clips)
    scale = _scale(trials, item)
    before = _shift(trials, item, scale)
    after = {}
    rng = np.random.default_rng(seed)
    for e in edits:
        after[e] = _shift(measure_all(edited(clips, trials, e, rng)), item, scale)
    return dict(before=before, after=after, influence=influence(trials, item)[:5], trials=trials)
