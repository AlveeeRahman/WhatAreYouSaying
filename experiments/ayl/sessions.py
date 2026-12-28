"""Simulated spoken sessions from real read speech, with a planted effect on one item or none."""


import numpy as np
import synth

from ayl import cit
from ayl.explain import Clip

ITEMS = ["one", "two", "three", "four", "five", "six"]


def speaker_cuts(rng, sr, n):
    """n stretches of speech from one LibriSpeech speaker, so pitch varies the way one voice varies."""
    spk = sorted(p for p in synth.LIBRI.iterdir() if p.is_dir())
    files = sorted(spk[rng.integers(len(spk))].rglob("*.flac"))
    return [synth.speech_cut(rng, sr, dur=0.40, files=files) for _ in range(n)]


def session(rng, sr=16000, rounds=20, probe="three", latency_shift=0.0, pitch_shift_st=0.0, snr=30):
    import librosa

    order = cit.schedule(ITEMS, rounds, int(rng.integers(1 << 30)))
    cuts = speaker_cuts(rng, sr, len(order))
    clips = []
    for it, y in zip(order, cuts, strict=True):
        lat = float(np.exp(rng.normal(np.log(0.8), 0.25)))
        if it == probe:
            lat += latency_shift
            if pitch_shift_st:
                y = librosa.effects.pitch_shift(y.astype(np.float32), sr=sr, n_steps=pitch_shift_st).astype(np.float64)
        q = 0.3
        x = synth.place([(q + lat, y)], q + lat + 0.9, sr, snr, rng)
        clips.append(Clip(it, x, sr, q))
    return clips
