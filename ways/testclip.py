"""A noisy test clip made from a clean speech clip, the same way every time.

    python -m ways.testclip speech.flac test.wav --snr 20 --gap 12 --fill room --burst 0.4 --seed 8001

The clean speech is cut in two at its quietest 100 ms frame in the middle third, so no word is split.
A gap of `gap` seconds goes between the two halves, filled with digital silence ("silence") or with
room tone ("room", pink noise `room_db` below the speech). Pink noise is added over the whole clip
`snr` dB below the speech. A burst, band-limited noise with a fast attack and a slow decay (in the
manner of a cough or a knock), of `burst` seconds is put in the middle of the gap, `burst_db` above
the speech. Every sample of noise comes from numpy's default_rng(seed), so the same speech and the
same settings give the same bytes. A JSON manifest next to the clip records the settings, where each
part lies in time, and the SHA-256 of the input and of the output.

Use a speech clip you may share, for example one LibriSpeech or VoiceBank-DEMAND file (both CC BY 4.0).
The noise is generated, so the clip carries no other licence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SR = 16000


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    """Pink (1/f power) noise of unit RMS."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    x = np.fft.irfft(spec / np.sqrt(f), n)
    return (x / max(_rms(x), 1e-12)).astype(np.float32)


def burst(n: int, rng: np.random.Generator, lo_hz: float = 300.0, hi_hz: float = 3000.0) -> np.ndarray:
    """Noise between lo_hz and hi_hz with a 10 ms attack and an exponential decay, unit RMS."""
    spec = np.fft.rfft(rng.standard_normal(n))
    hz = np.fft.rfftfreq(n, 1 / SR)
    spec[(hz < lo_hz) | (hz > hi_hz)] = 0
    x = np.fft.irfft(spec, n)
    t = np.arange(n) / SR
    env = np.minimum(t / 0.01, 1.0) * np.exp(-t / max(n / SR / 3, 1e-3))
    x = x * env
    return (x / max(_rms(x), 1e-12)).astype(np.float32)


def split_point(speech: np.ndarray, frame_s: float = 0.1) -> int:
    """Sample index at the centre of the quietest frame in the middle third of the clip."""
    f = int(frame_s * SR)
    n = len(speech) // f
    if n < 3:
        return len(speech) // 2
    energy = np.square(speech[: n * f].reshape(n, f), dtype=np.float64).sum(1)
    lo, hi = n // 3, max(n // 3 + 1, 2 * n // 3)
    k = lo + int(np.argmin(energy[lo:hi]))
    return k * f + f // 2


def make_clip(speech: np.ndarray, seed: int = 8001, snr_db: float | None = 20.0, gap_s: float = 12.0, fill: str = "room",
              room_db: float = -30.0, burst_s: float = 0.4, burst_db: float = 6.0) -> tuple[np.ndarray, dict]:
    """The test clip and its manifest. speech is 16 kHz mono float. snr_db None adds no background
    noise, burst_s 0 adds no burst. Levels are relative to the RMS of the clean speech."""
    if fill not in ("silence", "room"):
        raise ValueError(f"fill is 'silence' or 'room', not {fill!r}")
    if burst_s > gap_s:
        raise ValueError("the burst must fit inside the gap")
    rng = np.random.default_rng(seed)
    speech = np.asarray(speech, np.float32)
    level = _rms(speech)
    cut = split_point(speech)
    n_gap = int(round(gap_s * SR))
    gap = np.zeros(n_gap, np.float32) if fill == "silence" else pink(n_gap, rng) * level * 10 ** (room_db / 20)
    out = np.concatenate([speech[:cut], gap, speech[cut:]]).astype(np.float32)
    parts = [dict(kind="speech", start_s=0.0, end_s=cut / SR),
             dict(kind=f"gap ({fill})", start_s=cut / SR, end_s=(cut + n_gap) / SR)]
    if burst_s > 0:
        nb = int(round(burst_s * SR))
        b0 = cut + (n_gap - nb) // 2
        out[b0:b0 + nb] += burst(nb, rng) * level * 10 ** (burst_db / 20)
        parts.append(dict(kind="burst", start_s=b0 / SR, end_s=(b0 + nb) / SR))
    parts.append(dict(kind="speech", start_s=(cut + n_gap) / SR, end_s=len(out) / SR))
    if snr_db is not None:
        out += pink(len(out), rng) * level * 10 ** (-snr_db / 20)
    peak = float(np.abs(out).max())
    gain = 0.95 / peak if peak > 0.95 else 1.0
    out = (out * gain).astype(np.float32)
    manifest = dict(seed=seed, snr_db=snr_db, gap_s=gap_s, fill=fill, room_db=room_db if fill == "room" else None,
                    burst_s=burst_s, burst_db=burst_db if burst_s > 0 else None, gain=gain, duration_s=len(out) / SR,
                    speech_rms=level, parts=sorted(parts, key=lambda p: (p["start_s"], p["kind"] != "burst")))
    return out, manifest


def _db_or_none(s: str) -> float | None:
    return None if s.lower() == "none" else float(s)


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m ways.testclip", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("speech", help="a clean speech clip (any sample rate, mixed to mono)")
    p.add_argument("out", help="the test clip to write (.wav); the manifest goes next to it as .json")
    p.add_argument("--seed", type=int, default=8001)
    p.add_argument("--snr", type=_db_or_none, default=20.0, help="background pink noise, dB below the speech; --snr none for no noise")
    p.add_argument("--gap", type=float, default=12.0, help="seconds of gap inserted in the middle of the speech")
    p.add_argument("--fill", default="room", choices=["silence", "room"], help="what fills the gap")
    p.add_argument("--room-db", type=float, default=-30.0, help="room tone level relative to the speech, dB")
    p.add_argument("--burst", type=float, default=0.4, help="seconds of burst in the middle of the gap; 0 for none")
    p.add_argument("--burst-db", type=float, default=6.0, help="burst level relative to the speech, dB")
    a = p.parse_args(argv)
    import soundfile as sf

    wav, sr = sf.read(a.speech, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != SR:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    clip, man = make_clip(wav, seed=a.seed, snr_db=a.snr, gap_s=a.gap, fill=a.fill, room_db=a.room_db, burst_s=a.burst, burst_db=a.burst_db)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, clip, SR, subtype="PCM_16")
    from . import __version__

    man.update(speech=Path(a.speech).name, speech_sha256=_sha256(a.speech), clip=out.name, clip_sha256=_sha256(out), ways=__version__)
    out.with_suffix(".json").write_text(json.dumps(man, indent=1) + "\n")
    print(f"wrote {out} ({man['duration_s']:.1f} s) and {out.with_suffix('.json').name}")
    for part in man["parts"]:
        print(f"  {part['kind']:14} {part['start_s']:6.2f} to {part['end_s']:6.2f} s")


if __name__ == "__main__":
    main()
