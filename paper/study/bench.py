"""The speech benchmark (paper/design.md, section 4): LibriSpeech test-clean recordings with one inserted
pause each, split by speaker into dev and test.

Each speaker's chapters are cut into blocks of consecutive utterances of about BLOCK_S seconds of
speech. A block becomes one recording: its utterances joined by GAP_S of room tone, with one pause after
the middle utterance. The pause length and fill come from a balanced, seeded assignment over the
PAUSES x FILLS conditions within each split. All noise is seeded, so the build gives the same bytes every
time.

Usage: python -m paper.study.bench build
Writes experiments/cache/neurips/bench/<split>/<recording>.wav (not committed),
paper/results/bench/manifest.json and paper/results/bench/provenance__build.json.
"""
import sys

import numpy as np
import soundfile as sf

from paper.study.common import CACHE, LIBRISPEECH, RESULTS, SEEDS, SR, code_state, provenance, write_json

BLOCK_S = 45.0
MIN_BLOCK_S = 25.0
MIN_UTTS = 4
GAP_S = 0.6
TAIL_S = 2.0
PAUSES = (10.0, 20.0, 30.0)
FILLS = ("silence", "room", "noise", "bursts")
ROOM_DB = -35.0
NOISE_DB = -15.0
OUT = RESULTS / "bench"
AUDIO = CACHE / "bench"


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def speakers():
    """test-clean speakers with their sex, from SPEAKERS.TXT (ids only, no reader names)."""
    out = {}
    for line in (LIBRISPEECH / "SPEAKERS.TXT").read_text().splitlines():
        if line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == "test-clean":
            out[parts[0]] = parts[1]
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def split_speakers():
    """Half of each sex to dev and half to test, by a seeded permutation."""
    spk = speakers()
    rng = np.random.default_rng(SEEDS["split"])
    split = {}
    for sex in ("F", "M"):
        ids = [s for s, x in spk.items() if x == sex]
        order = rng.permutation(len(ids))
        for rank, i in enumerate(order):
            split[ids[i]] = "dev" if rank < len(ids) // 2 else "test"
    return {s: (split[s], spk[s]) for s in spk}


def blocks(speaker):
    """Blocks of consecutive utterances of one speaker, chapter by chapter, about BLOCK_S of speech each."""
    out = []
    for chapter in sorted((LIBRISPEECH / "test-clean" / speaker).iterdir(), key=lambda p: int(p.name)):
        trans = chapter / f"{speaker}-{chapter.name}.trans.txt"
        lines = [ln.split(" ", 1) for ln in trans.read_text().splitlines() if ln.strip()]
        cur, total = [], 0.0
        for uid, text in lines:
            info = sf.info(chapter / f"{uid}.flac")
            cur.append((uid, text, chapter / f"{uid}.flac"))
            total += info.frames / info.samplerate
            if total >= BLOCK_S:
                out.append(cur)
                cur, total = [], 0.0
        if cur and total >= MIN_BLOCK_S and len(cur) >= MIN_UTTS:
            out.append(cur)
    return [b for b in out if len(b) >= 2]


def _fill(kind, n, level, rng):
    from ways.testclip import burst, pink

    if kind == "silence":
        return np.zeros(n, np.float32)
    db = NOISE_DB if kind == "noise" else ROOM_DB
    x = pink(n, rng) * level * 10 ** (db / 20)
    if kind == "bursts":
        for _ in range(int(rng.integers(3, 6))):
            nb = int(rng.uniform(0.25, 0.6) * SR)
            at = int(rng.integers(int(0.5 * SR), n - nb - int(0.5 * SR)))
            x[at:at + nb] += burst(nb, rng) * level * 10 ** (rng.uniform(0.0, 6.0) / 20)
    return x.astype(np.float32)


def plan():
    """Every recording to build: split, speaker, sex, the block and its condition. The conditions are
    dealt within each split from a seeded permutation of PAUSES x FILLS, cycled, so each split holds every
    condition in nearly equal numbers."""
    conditions = [(p, f) for p in PAUSES for f in FILLS]
    rows = []
    for spk, (split, sex) in split_speakers().items():
        for bi, b in enumerate(blocks(spk)):
            rows.append(dict(split=split, speaker=spk, sex=sex, block=bi, utts=b))
    rng = np.random.default_rng(SEEDS["build"])
    for split in ("dev", "test"):
        idx = [i for i, r in enumerate(rows) if r["split"] == split]
        deck = []
        while len(deck) < len(idx):
            deck += [conditions[j] for j in rng.permutation(len(conditions))]
        for i, (pause, fill) in zip(idx, deck, strict=False):
            rows[i]["pause_s"], rows[i]["fill"] = pause, fill
    return rows


def build():
    from ways.provenance import sha256
    from ways.testclip import pink

    assert (LIBRISPEECH / "test-clean").exists(), f"LibriSpeech test-clean not found at {LIBRISPEECH} (see docs/reproducibility.md)"
    dirty = code_state()
    rows, inputs, written = plan(), {}, {}
    manifest = []
    for r in rows:
        utts = []
        for uid, text, path in r["utts"]:
            w, sr = sf.read(path, dtype="float32")
            assert sr == SR, path
            utts.append((uid, text, w))
            inputs[uid] = str(path)
        level = _rms(np.concatenate([u[2] for u in utts]))
        mid = len(utts) // 2
        rid = f"{r['speaker']}-{r['block']:02d}_{r['fill']}_{r['pause_s']:g}s"
        crng = np.random.default_rng([SEEDS["build"], int(r["speaker"]), r["block"]])
        parts, segs, t, pause_at = [], [], 0.0, None
        for i, (uid, text, w) in enumerate(utts):
            parts.append(w)
            segs.append(dict(uid=uid, text=text, start_s=t, end_s=t + len(w) / SR))
            t += len(w) / SR
            if i == mid - 1:
                n = int(r["pause_s"] * SR)
                parts.append(_fill(r["fill"], n, level, crng))
                pause_at = (t, t + r["pause_s"])
                t += r["pause_s"]
            else:
                n = int((GAP_S if i < len(utts) - 1 else TAIL_S) * SR)
                parts.append(pink(n, crng) * level * 10 ** (ROOM_DB / 20))
                t += n / SR
        wav = np.concatenate(parts).astype(np.float32)
        wav *= min(1.0, 0.95 / float(np.abs(wav).max()))
        out = AUDIO / r["split"] / f"{rid}.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, wav, SR, subtype="PCM_16")
        written[rid] = sha256(out)
        manifest.append(dict(recording=rid, split=r["split"], speaker=r["speaker"], sex=r["sex"], chapter=utts[0][0].split("-")[1],
                             block=r["block"], fill=r["fill"], pause_s=r["pause_s"], pause_start=pause_at[0], pause_end=pause_at[1],
                             duration=len(wav) / SR, speech_s=sum(len(u[2]) for u in utts) / SR, utterances=segs, sha256=written[rid]))
    write_json(OUT / "manifest.json", manifest)
    provenance(OUT / "provenance__build.json", dirty, inputs=inputs, seeds={k: SEEDS[k] for k in ("split", "build")},
               extra=dict(step="bench build", block_s=BLOCK_S, pauses=PAUSES, fills=FILLS, room_db=ROOM_DB, noise_db=NOISE_DB,
                          recordings=written))
    for split in ("dev", "test"):
        m = [x for x in manifest if x["split"] == split]
        print(f"{split}: {len(m)} recordings from {len({x['speaker'] for x in m})} speakers, "
              f"{sum(x['duration'] for x in m) / 3600:.2f} h ({sum(x['speech_s'] for x in m) / 3600:.2f} h of speech)")


def load(split=None):
    """The manifest, or the part of it for one split."""
    import json

    m = json.loads((OUT / "manifest.json").read_text())
    return [r for r in m if split is None or r["split"] == split]


if __name__ == "__main__":
    {"build": build}[sys.argv[1]]()
