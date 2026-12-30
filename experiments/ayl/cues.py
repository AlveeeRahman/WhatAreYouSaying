"""Planted speech cues with exact frame labels, in the style of AADD's degradation synthesiser.

One call to `CueSynth.make` turns clean read speech into an 8 s window with zero to three planted cues and a
target of shape [frames, cues] on AADD's 20 ms grid, plus an ignore mask.

Cues:
  pause         every silent gap of 0.26 s or more inside speech, natural or inserted (labelled from the signal)
  filled_pause  an "uh"-like sound built from a steady vowel of the same speaker, inserted at a silence
  pitch_up      a stretch raised by 1 to 4 semitones
  rate_slow     a stretch slowed to 0.75 to 0.92 of its speed
  rate_fast     a stretch sped up to 1.10 to 1.35 times its speed
  louder        a stretch made 3 to 9 dB louder

Controls against learning the editing instead of the cue:
  * Sham edits run the same code with no net change: a splice that inserts nothing, a pitch shift up and back
    down by the same step, a time stretch and its inverse. They carry the editing artefacts without the cue. Their
    frames carry no cue label and are marked in `sham` for evaluation.
  * Insertions are spliced only inside silences, with a 10 ms overlap-add on both sides.
  * AADD's own degradations (noise, reverb, codecs, filters, hum, clipping, packet loss) are added on top, so the
    recording channel varies independently of the cues. Their labels are not trained.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SR = 16000
FRAME = 320
HOP = 160
CUES = ["pause", "filled_pause", "pitch_up", "rate_slow", "rate_fast", "louder"]
BIT = {c: np.uint8(1 << i) for i, c in enumerate(CUES)}
SHAM = np.uint8(1 << 7)
XFADE = 160
PAUSE_MIN_FRAMES = 13
NUISANCE_OFF = {"pitch_shift": 0.0, "time_stretch": 0.0}
RANGES = {
    "train": dict(pause=(0.3, 1.5), pitch=(1.0, 4.0), slow=(0.75, 0.92), fast=(1.10, 1.35), louder=(3.0, 9.0)),
    "wide": dict(pause=(0.15, 1.5), pitch=(0.5, 4.0), slow=(0.85, 0.95), fast=(1.05, 1.30), louder=(1.5, 9.0)),
}


@dataclass
class Edit:
    kind: str
    start: int
    end: int
    params: dict = field(default_factory=dict)


def frame_db(x: np.ndarray, frame: int = FRAME) -> np.ndarray:
    n = len(x) // frame
    e = (x[: n * frame].astype(np.float64).reshape(n, frame) ** 2).mean(1)
    return 10 * np.log10(e + 1e-12)


def silent_frames(x: np.ndarray, frame: int = FRAME) -> np.ndarray:
    """Frames well below the speech level of this signal: 25 dB under its 95th percentile, or 8 dB over its floor
    when the floor is high, but never closer than 40 dB under the speech level."""
    e = frame_db(x, frame)
    if not len(e):
        return np.zeros(0, bool)
    ref, floor = np.percentile(e, 95), np.percentile(e, 10)
    thr = min(ref - 25.0, max(ref - 40.0, floor + 8.0))
    return e < thr


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            k = i
            while k < n and mask[k]:
                k += 1
            out.append((i, k))
            i = k
        else:
            i += 1
    return out


def join(a: np.ndarray, b: np.ndarray, la: np.ndarray, lb: np.ndarray, f: int = XFADE):
    """Overlap-add a and b over f samples, with labels carried along (the overlap takes the union)."""
    f = min(f, len(a), len(b))
    if f == 0:
        return np.concatenate([a, b]), np.concatenate([la, lb])
    w = np.linspace(0.0, 1.0, f, dtype=np.float32)
    mid = a[-f:] * (1 - w) + b[:f] * w
    lm = la[-f:] | lb[:f]
    return np.concatenate([a[:-f], mid, b[f:]]).astype(np.float32), np.concatenate([la[:-f], lm, lb[f:]])


def background(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n samples of this recording's own background, tiled from its quietest silent frames with crossfades, or
    white noise at its floor level when it has too few silent frames."""
    e = frame_db(x)
    if len(e) < 4:
        return np.zeros(n, np.float32)
    sil = silent_frames(x)
    quiet = [i for i in np.argsort(e)[: max(4, len(e) // 10)] if sil[i]]
    if len(quiet) < 4:
        level = 10 ** (np.percentile(e, 5) / 20)
        return (rng.standard_normal(n) * level).astype(np.float32)
    pool = np.concatenate([x[i * FRAME : (i + 1) * FRAME] for i in np.sort(quiet)]).astype(np.float32)
    out = np.zeros(0, np.float32)
    lab = np.zeros(0, np.uint8)
    while len(out) < n + XFADE:
        o = int(rng.integers(0, max(1, len(pool) - FRAME * 4)))
        piece = pool[o : o + FRAME * 4]
        out, lab = join(out, piece, lab, np.zeros(len(piece), np.uint8)) if len(out) else (piece.copy(), np.zeros(len(piece), np.uint8))
    return out[:n]


def steady_vowel(x: np.ndarray, rng: np.random.Generator):
    """A 100 to 160 ms stretch of steady voicing: high periodicity and a stable period over 10 ms hops.
    Returns (segment, period in samples) or None."""
    win, hop = 640, 160
    lo, hi = SR // 400, SR // 70
    n = (len(x) - win) // hop
    if n < 20:
        return None
    e = frame_db(x, hop)[: n]
    loud = e > np.percentile(e, 50)
    per = np.zeros(n)
    lag = np.zeros(n, int)
    for i in np.nonzero(loud)[0]:
        s = x[i * hop : i * hop + win].astype(np.float64)
        s = s - s.mean()
        spec = np.fft.rfft(s, 2 * win)
        ac = np.fft.irfft(spec * np.conj(spec))[: win]
        if ac[0] <= 0:
            continue
        k = lo + int(np.argmax(ac[lo:hi]))
        per[i], lag[i] = ac[k] / ac[0], k
    good = (per > 0.75) & loud
    for i in range(1, n):
        if good[i] and good[i - 1] and abs(lag[i] - lag[i - 1]) > 0.05 * lag[i - 1]:
            good[i] = False
    cands = [(a, b) for a, b in runs(good) if b - a >= 10]
    if not cands:
        return None
    a, b = cands[int(rng.integers(len(cands)))]
    length = int(rng.integers(10, min(16, b - a) + 1))
    s0 = (a + int(rng.integers(0, b - a - length + 1))) * hop
    seg = x[s0 : s0 + length * hop + win - hop].astype(np.float32)
    return seg, int(np.median(lag[a:b]))


def make_filler(seg: np.ndarray, period: int, n: int) -> np.ndarray:
    """Stretch a steady vowel to n samples by Hann overlap-add with a hop that is a whole number of periods."""
    win = len(seg) // 2 * 2
    hop = max(period, (win // 2) // period * period)
    w = np.hanning(win).astype(np.float32)
    out = np.zeros(n + win, np.float32)
    norm = np.zeros(n + win, np.float32)
    pos, src = 0, 0
    while pos < n:
        piece = seg[src : src + win]
        if len(piece) < win:
            src = 0
            continue
        out[pos : pos + win] += piece * w
        norm[pos : pos + win] += w
        pos += hop
        src = (src + hop) % max(1, len(seg) - win + 1) if len(seg) > win else 0
    out = out[:n] / np.maximum(norm[:n], 1e-3)
    env = np.ones(n, np.float32)
    a, d = min(n // 4, SR // 50), min(n // 2, SR * 3 // 50)
    env[:a] = np.linspace(0, 1, a)
    env[n - d :] = np.linspace(1, 0, d)
    return out * env


class CueSynth:
    def __init__(self, seconds: float = 8.0, ranges: str = "train", p_cues=(0.15, 0.35, 0.3, 0.2), p_sham: float = 0.35, nuisance=None,
                 p_nuisance: float = 0.6, boundary_ignore_frames: int = 2, matched: bool = False):
        self.n = int(seconds * SR)
        self.nf = self.n // FRAME
        self.p_cues = np.asarray(p_cues) / np.sum(p_cues)
        self.p_sham = p_sham
        self.nuisance = nuisance
        self.p_nuisance = p_nuisance
        self.bi = boundary_ignore_frames
        self.r = RANGES[ranges]
        self.matched = matched

    def _silence_points(self, x, lab):
        sil = silent_frames(x)
        pts = []
        for a, b in runs(sil):
            if b - a >= 2:
                c = (a + b) // 2 * FRAME
                if XFADE < c < len(x) - XFADE and not lab[max(0, c - FRAME) : c + FRAME].any():
                    pts.append(c)
        return pts

    def _free_region(self, x, lab, rng, lo_s, hi_s, need_speech=True):
        sil = silent_frames(x)
        for _ in range(20):
            d = int(rng.uniform(lo_s, hi_s) * SR)
            if d >= len(x) - 2 * XFADE:
                return None
            s = int(rng.integers(XFADE, len(x) - d - XFADE))
            if lab[s - XFADE : s + d + XFADE].any():
                continue
            if need_speech and (~sil[s // FRAME : (s + d) // FRAME]).mean() < 0.6:
                continue
            return s, s + d
        return None

    def insert_pause(self, x, lab, rng, sham=False, dur=None):
        pts = self._silence_points(x, lab)
        if not pts:
            return x, lab, None
        p = pts[int(rng.integers(len(pts)))]
        if sham:
            x, lab = join(x[:p], x[p:], lab[:p], lab[p:])
            lab[max(0, p - FRAME) : p + FRAME] |= SHAM
            return x, lab, Edit("sham_splice", p, p)
        d = int((rng.uniform(*self.r["pause"]) if dur is None else dur) * SR)
        fill = background(x, d + 2 * XFADE, rng)
        lf = np.zeros(len(fill), np.uint8)
        a, la = join(x[:p], fill, lab[:p], lf)
        x, lab = join(a, x[p:], la, lab[p:])
        return x, lab, Edit("pause", p, p + d)

    def insert_filler(self, x, lab, rng):
        pts = self._silence_points(x, lab)
        v = steady_vowel(x, rng)
        if not pts or v is None:
            return x, lab, None
        seg, period = v
        p = pts[int(rng.integers(len(pts)))]
        n = int(rng.uniform(0.25, 0.7) * SR)
        f = make_filler(seg, period, n)
        ref = np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-9
        f = f / (np.sqrt(np.mean(f.astype(np.float64) ** 2)) + 1e-9) * ref * float(rng.uniform(0.5, 0.9))
        gap1, gap2 = (background(x, int(rng.uniform(0.05, 0.25) * SR) + XFADE, rng) for _ in range(2))
        lf = np.full(len(f), BIT["filled_pause"], np.uint8)
        piece, lp = join(gap1, f, np.zeros(len(gap1), np.uint8), lf)
        piece, lp = join(piece, gap2, lp, np.zeros(len(gap2), np.uint8))
        lp[lp != 0] = BIT["filled_pause"]
        a, la = join(x[:p], piece, lab[:p], lp)
        x, lab = join(a, x[p:], la, lab[p:])
        return x, lab, Edit("filled_pause", p, p + len(piece), dict(period=period))

    def pitch_up(self, x, lab, rng, sham=False, st=None):
        import librosa

        r = self._free_region(x, lab, rng, 0.6, 2.5)
        if r is None:
            return x, lab, None
        s, e = r
        st = float(rng.uniform(*self.r["pitch"])) if st is None else float(st)
        m = XFADE * 10
        a, b = max(0, s - m), min(len(x), e + m)
        y = librosa.effects.pitch_shift(x[a:b], sr=SR, n_steps=st, n_fft=1024)[: b - a]
        if sham:
            y = librosa.effects.pitch_shift(y, sr=SR, n_steps=-st, n_fft=1024)[: b - a]
        w = np.zeros(b - a, np.float32)
        w[s - a : e - a] = 1.0
        ramp = np.linspace(0, 1, XFADE, dtype=np.float32)
        w[s - a : s - a + XFADE] = ramp
        w[e - a - XFADE : e - a] = ramp[::-1]
        out = x.copy()
        out[a:b] = x[a:b] * (1 - w) + y * w
        lab[s:e] |= SHAM if sham else BIT["pitch_up"]
        return out.astype(np.float32), lab, Edit("sham_pitch" if sham else "pitch_up", s, e, dict(semitones=0.0 if sham else st, processed=st))

    def rate(self, x, lab, rng, sham=False, rt=None):
        import librosa

        r = self._free_region(x, lab, rng, 0.8, 3.0)
        if r is None:
            return x, lab, None
        s, e = r
        if rt is None:
            rt = float(rng.uniform(*self.r["slow"])) if rng.random() < 0.5 else float(rng.uniform(*self.r["fast"]))
        kind = "sham_rate" if sham else ("rate_slow" if rt < 1 else "rate_fast")
        z = librosa.effects.time_stretch(x[s:e], rate=rt, n_fft=1024).astype(np.float32)
        if sham:
            z = librosa.effects.time_stretch(z, rate=1 / rt, n_fft=1024).astype(np.float32)
        lz = np.full(len(z), SHAM if sham else BIT[kind], np.uint8)
        a, la = join(x[:s], z, lab[:s], lz)
        x, lab = join(a, x[e:], la, lab[e:])
        return x, lab, Edit(kind, s, s + len(z), dict(rate=1.0 if sham else rt, processed=rt))

    def pitch_up_matched(self, x, lab, rng, sham=False, st=None):
        """Matched processing: the whole signal is shifted up by a random step and back down, so every sample passes
        through the vocoder twice. Inside the cue region the second pass leaves a net rise. A sham is the same with
        no net rise, so the editing leaves the same trace with or without the cue."""
        import librosa

        r = self._free_region(x, lab, rng, 0.6, 2.5)
        if r is None:
            return x, lab, None
        s, e = r
        st = float(rng.uniform(*self.r["pitch"])) if st is None else float(st)
        step = float(rng.uniform(1.0, 4.0)) * float(rng.choice([-1.0, 1.0]))
        up = librosa.effects.pitch_shift(x, sr=SR, n_steps=step, n_fft=1024)[: len(x)]
        out = librosa.effects.pitch_shift(up, sr=SR, n_steps=-step, n_fft=1024)[: len(x)].astype(np.float32)
        if not sham:
            cue = librosa.effects.pitch_shift(up, sr=SR, n_steps=-step + st, n_fft=1024)[: len(x)]
            w = np.zeros(len(x), np.float32)
            w[s:e] = 1.0
            ramp = np.linspace(0, 1, XFADE, dtype=np.float32)
            w[s : s + XFADE] = ramp
            w[e - XFADE : e] = ramp[::-1]
            out = (out * (1 - w) + cue * w).astype(np.float32)
        lab[s:e] |= SHAM if sham else BIT["pitch_up"]
        return out, lab, Edit("sham_pitch" if sham else "pitch_up", s, e, dict(semitones=0.0 if sham else st, processed=step))

    def rate_matched(self, x, lab, rng, sham=False, rt=None):
        """Matched processing: the signal is cut in three at the region edges and each piece is stretched by a random
        factor and then stretched back, with a net change only inside the region. A sham makes the same cuts and
        passes with no net change."""
        import librosa

        r = self._free_region(x, lab, rng, 0.8, 3.0)
        if r is None:
            return x, lab, None
        s, e = r
        if rt is None:
            rt = float(rng.uniform(*self.r["slow"])) if rng.random() < 0.5 else float(rng.uniform(*self.r["fast"]))
        kind = "sham_rate" if sham else ("rate_slow" if rt < 1 else "rate_fast")
        r1 = float(rng.uniform(0.75, 0.92)) if rng.random() < 0.5 else float(rng.uniform(1.10, 1.35))
        pieces = []
        for (a, b), net in (((0, s), 1.0), ((s, e), 1.0 if sham else rt), ((e, len(x)), 1.0)):
            seg = x[a:b]
            if len(seg) < 2048:
                pieces.append((seg.astype(np.float32), lab[a:b].copy()))
                continue
            z = librosa.effects.time_stretch(librosa.effects.time_stretch(seg, rate=r1, n_fft=1024), rate=net / r1, n_fft=1024)
            z = z.astype(np.float32)
            idx = np.minimum((np.arange(len(z)) * (len(seg) / len(z))).astype(int), len(seg) - 1)
            lz = lab[a:b][idx]
            if (a, b) == (s, e):
                lz = lz | (SHAM if sham else BIT[kind])
            pieces.append((z, lz))
        out, lo = pieces[0]
        start = len(out)
        for k, (z, lz) in enumerate(pieces[1:]):
            out, lo = join(out, z, lo, lz)
            if k == 0:
                start = len(out) - len(z)
        end = start + len(pieces[1][0])
        return out, lo, Edit(kind, start, end, dict(rate=1.0 if sham else rt, processed=r1))

    def louder(self, x, lab, rng, db=None):
        r = self._free_region(x, lab, rng, 0.6, 2.5)
        if r is None:
            return x, lab, None
        s, e = r
        g = 10 ** ((float(rng.uniform(*self.r["louder"])) if db is None else float(db)) / 20)
        w = np.ones(e - s, np.float32) * g
        ramp = np.linspace(1, g, 800, dtype=np.float32)
        w[:800], w[-800:] = ramp, ramp[::-1]
        out = x.copy()
        out[s:e] = x[s:e] * w
        lab[s:e] |= BIT["louder"]
        return out, lab, Edit("louder", s, e, dict(gain_db=20 * math.log10(g)))

    def plant(self, x, rng):
        """Plant cues and sham edits in a clean source longer than the window. Returns (audio, sample labels, edits)."""
        x = np.asarray(x, np.float32)
        lab = np.zeros(len(x), np.uint8)
        k = int(rng.choice(len(self.p_cues), p=self.p_cues))
        kinds = list(rng.choice(["pause", "filled_pause", "pitch_up", "rate", "louder"], size=k, replace=False))
        shams = [s for s in ("sham_splice", "sham_pitch", "sham_rate") if rng.random() < self.p_sham]
        order = [kinds[i] for i in rng.permutation(len(kinds))] + shams
        edits = []
        pitch = self.pitch_up_matched if self.matched else self.pitch_up
        rate = self.rate_matched if self.matched else self.rate
        table = {"pause": (self.insert_pause, {}), "filled_pause": (self.insert_filler, {}), "pitch_up": (pitch, {}),
                 "rate": (rate, {}), "louder": (self.louder, {}), "sham_splice": (self.insert_pause, {"sham": True}),
                 "sham_pitch": (pitch, {"sham": True}), "sham_rate": (rate, {"sham": True})}
        for kind in order:
            fn, kw = table[kind]
            x, lab, ev = fn(x, lab, rng, **kw)
            if ev is not None:
                edits.append(ev)
        return x, lab, edits

    def frame_labels(self, x, lab):
        """Frame targets [F, C], ignore mask [F, C] and sham frames [F] for a window of exactly n samples."""
        F, C = self.nf, len(CUES)
        target = np.zeros((F, C), np.float32)
        ignore = np.zeros((F, C), bool)
        L = lab[: F * FRAME].reshape(F, FRAME)
        sil = silent_frames(x)[:F]
        for j, c in enumerate(CUES[1:], start=1):
            frac = ((L & BIT[c]) != 0).mean(1)
            on = frac > 0.5
            if c in ("pitch_up", "rate_slow", "rate_fast", "louder"):
                ignore[on & sil, j] = True
                on = on & ~sil
            target[on, j] = 1.0
            ignore[(frac > 0) & (frac <= 0.5), j] = True
            for a, b in runs(frac > 0):
                for edge in (a, b):
                    if 0 < edge < F:
                        ignore[max(0, edge - self.bi) : min(F, edge + self.bi), j] = True
        speech = ~sil | (target[:, 1] > 0)
        for a, b in runs(~speech):
            if a == 0 or b == F:
                ignore[a:b, 0] = True
            elif b - a >= PAUSE_MIN_FRAMES:
                target[a:b, 0] = 1.0
                ignore[max(0, a - 1) : a + 1, 0] = True
                ignore[b - 1 : min(F, b + 1), 0] = True
            elif b - a >= PAUSE_MIN_FRAMES - 3:
                ignore[a:b, 0] = True
        sham = ((L & SHAM) != 0).any(1)
        return target, ignore, sham

    def make(self, source: np.ndarray, rng: np.random.Generator):
        """source: clean speech of at least 1.4 times the window. Returns (audio [n], target [F, C], ignore [F, C],
        sham [F], edits)."""
        x, lab, edits = self.plant(source, rng)
        if len(x) < self.n:
            pad = self.n - len(x)
            x = np.concatenate([x, background(x, pad, rng)])
            lab = np.concatenate([lab, np.zeros(pad, np.uint8)])
        o = int(rng.integers(0, len(x) - self.n + 1))
        x, lab = x[o : o + self.n].copy(), lab[o : o + self.n].copy()
        target, ignore, sham = self.frame_labels(x, lab)
        peak = np.abs(x).max() + 1e-9
        x = (x * (float(rng.uniform(0.2, 0.9)) / peak)).astype(np.float32)
        if self.nuisance is not None and rng.random() < self.p_nuisance:
            evs = [e for e in self.nuisance.sample_events(rng) if e.cls not in NUISANCE_OFF]
            if evs:
                x, _, _, _ = self.nuisance.make(x, rng, events=evs)
        return x.astype(np.float32), target, ignore, sham, [(e.kind, e.start - o, e.end - o, e.params) for e in edits]
