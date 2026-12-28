"""Test audio with known ground truth: synthetic vowels and real speech cut at an exact onset."""

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

LIBRI = Path(__file__).resolve().parents[1] / "cache/librispeech/LibriSpeech/test-clean"


def resonator(x, f, bw, sr):
    r = np.exp(-np.pi * bw / sr)
    th = 2 * np.pi * f / sr
    a = [1.0, -2 * r * np.cos(th), r * r]
    b = [1.0 - r]
    return lfilter(b, a, x)


def vowel(f0, dur, sr, formants=((500, 80), (900, 90), (2400, 120)), vibrato_cents=0.0, rng=None):
    """A vowel from a glottal pulse train at f0 Hz through three formant resonators, 10 ms rise and 30 ms fall."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    cents = vibrato_cents * np.sin(2 * np.pi * 5.0 * t)
    inst = f0 * 2 ** (cents / 1200)
    phase = np.cumsum(inst) / sr
    src = np.diff(np.floor(phase), prepend=0.0)
    src = np.convolve(src, np.hanning(max(3, int(0.002 * sr))), mode="same")
    y = src
    for f, bw in formants:
        y = resonator(y, f, bw, sr)
    env = np.ones(n)
    a, r = int(0.010 * sr), int(0.030 * sr)
    env[:a] = np.linspace(0, 1, a)
    env[-r:] = np.linspace(1, 0, r)
    y = y * env
    return (y / (np.max(np.abs(y)) + 1e-12) * 0.3).astype(np.float64)


def speech_cut(rng, sr, dur=0.45, files=None):
    """A stretch of real read speech that starts inside a loud vowel, so its onset is exact."""
    files = files or sorted(LIBRI.rglob("*.flac"))
    while True:
        x, fs = sf.read(str(files[rng.integers(len(files))]))
        if fs != sr:
            from ayl.measure import to_rate

            x = to_rate(x, fs, sr).astype(np.float64)
        w = int(0.01 * sr)
        e = np.convolve(x * x, np.ones(w) / w, mode="same")
        hi = np.percentile(e, 90)
        cand = np.where(e[: len(x) - int(dur * sr)] > hi * 0.5)[0]
        if len(cand) < 10:
            continue
        s = int(cand[rng.integers(len(cand))])
        y = x[s : s + int(dur * sr)].copy()
        f, g = int(0.002 * sr), int(0.020 * sr)
        y[:f] *= np.linspace(0, 1, f)
        y[-g:] *= np.linspace(1, 0, g)
        return y / (np.sqrt(np.mean(y * y)) + 1e-12) * 0.05


def place(segments, total, sr, snr_db, rng, noise="pink"):
    """Put (start, signal) pairs into a window of total seconds with noise at snr_db below the speech level."""
    out = np.zeros(int(total * sr))
    lev = []
    for start, y in segments:
        i = int(round(start * sr))
        out[i : i + len(y)] += y[: len(out) - i]
        lev.append(np.sqrt(np.mean(y * y)))
    if snr_db is not None:
        w = rng.standard_normal(len(out))
        if noise == "pink":
            f = np.fft.rfftfreq(len(w), 1 / sr)
            W = np.fft.rfft(w) / np.sqrt(np.maximum(f, 20.0))
            w = np.fft.irfft(W, n=len(w))
        w = w / np.sqrt(np.mean(w * w)) * float(np.mean(lev)) * 10 ** (-snr_db / 20)
        out = out + w
    return out.astype(np.float32)


CODECS = {
    "none": None,
    "mp3_64k": ["-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3"],
    "opus_24k": ["-c:a", "libopus", "-b:a", "24k", "-f", "ogg"],
    "phone_mulaw_8k": ["-ar", "8000", "-c:a", "pcm_mulaw", "-f", "wav"],
}


def codec(x, sr, name):
    """Encode and decode through ffmpeg pipes, in memory, and return audio at the original rate."""
    args = CODECS[name]
    if args is None:
        return x
    raw = np.clip(x, -1, 1).astype(np.float32).tobytes()
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", *args, "-"], input=raw, capture_output=True, check=True).stdout
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-"], input=enc, capture_output=True, check=True).stdout
    y = np.frombuffer(dec, dtype=np.float32)
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]
