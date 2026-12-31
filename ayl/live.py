"""The card test: a spoken concealed-information session, run live from a microphone or from any audio source.

The microphone is read through `arecord` into memory. No audio, transcript or log is written. Each answer's
audio is kept in memory only until the session's report has been printed, then dropped. A numbers-only summary
is written only when the person asks for it.
"""

import json
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

from ayl import cit
from ayl.explain import Clip, explain
from ayl.measure import energy_db, measure_answer

SR = 16000
CARDS = ["ace", "two", "three", "four", "five", "six"]
PRE_S = 0.3
MIN_WINDOW_S = 1.5
MAX_WINDOW_S = 6.0
STEP_S = 0.25
TAIL_S = 0.6
MIN_SNR_DB = 20.0
CONSENT = """Before you start: AYL measures timing and voice to compare one item with matched items. It is a research tool,
not a lie detector, and it never says whether anyone lied. Use it only on your own voice, or on someone who has
given you their written consent in advance (California Penal Code section 637.3 requires that for voice analysis
used to judge truthfulness). Never use it to screen employees or job applicants: the US Employee Polygraph
Protection Act names voice stress analysers as lie detectors and gives private employers no exemption for them.
This is not legal advice."""


class Microphone:
    """A live mono 16 kHz stream from arecord, held in memory. Sample positions are counted from the start."""

    def __init__(self, device=None, chunk=80, cmd=None):
        if cmd is None and shutil.which("arecord") is None:
            raise RuntimeError("AYL reads the microphone through arecord, which this system does not have. On Linux, install alsa-utils.")
        cmd = cmd or ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(SR), "-c", "1", "--buffer-time=40000", "--period-time=5000"]
        if device and cmd[0] == "arecord":
            cmd += ["-D", device]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.chunk = chunk
        self.parts = []
        self.base = 0
        self.n = 0
        self.lock = threading.Lock()
        self.alive = True
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        while self.alive:
            b = self.p.stdout.read(self.chunk * 2)
            if not b:
                break
            a = np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0
            with self.lock:
                self.parts.append(a)
                self.n += len(a)

    def now(self):
        with self.lock:
            return self.n

    def take(self, start, end):
        deadline = time.time() + (end - self.now()) / SR + 2.0
        while self.now() < end:
            if time.time() > deadline or self.p.poll() is not None:
                raise RuntimeError("the microphone stopped sending audio (is arecord able to open the device?)")
            time.sleep(0.01)
        with self.lock:
            x = np.concatenate(self.parts)
            self.parts = [x]
            return x[max(0, start - self.base) : end - self.base].copy()

    def forget(self, before):
        """Drop every sample before this position from memory."""
        with self.lock:
            x = np.concatenate(self.parts) if self.parts else np.zeros(0, np.float32)
            k = min(len(x), max(0, before - self.base))
            self.parts = [x[k:]]
            self.base += k

    def close(self):
        self.alive = False
        self.p.terminate()
        self.p.wait(timeout=2)
        self.parts = []


@dataclass
class Report:
    trials: list
    ranking: list
    result: object
    explanation: dict | None
    snr_db: float


def snr_check(noise, speech):
    """Voice level over background: the median energy of the answer itself (pass only the answer's own samples)
    against the median energy before the question."""
    _, en = energy_db(noise, SR)
    _, es = energy_db(speech, SR)
    if not len(en) or not len(es):
        return float("nan")
    return float(np.median(es) - np.median(en))


def capture_answer(capture, q):
    """Read from the question until the answer has ended: at least MIN_WINDOW_S, then in steps of STEP_S until the
    voice has been followed by TAIL_S of quiet, and never past MAX_WINDOW_S. A slow answer is not cut off."""
    start = q - int(PRE_S * SR)
    end = q + int(MIN_WINDOW_S * SR)
    while True:
        x = capture(start, end)
        noise = x[: int(PRE_S * SR)]
        _, en = energy_db(noise, SR)
        t, e = energy_db(x, SR)
        if len(en) and len(e):
            loud = (e > np.median(en) + 12.0) & (t > PRE_S)
            if loud.any():
                last = t[np.nonzero(loud)[0][-1]]
                if len(x) / SR - last >= TAIL_S:
                    return x
        if end >= q + int(MAX_WINDOW_S * SR):
            return x
        end = min(end + int(STEP_S * SR), q + int(MAX_WINDOW_S * SR))


def run_session(ask, capture, items=CARDS, rounds=20, seed=0, pick=None, do_explain=False, pause=(0.8, 1.5)):
    """ask(item) shows the question and returns the sample position at which it appeared.
    capture(start, end) returns the audio between two sample positions. pick() returns the chosen item or None,
    and is called after the last answer, while the audio is still in memory. Returns a Report.
    """
    rng = np.random.default_rng(seed)
    order = cit.schedule(items, rounds, seed)
    clips, trials, levels = [], [], []
    for it in order:
        q = ask(it)
        x = capture_answer(capture, q)
        a = measure_answer(x, SR, PRE_S)
        clips.append(Clip(it, x, SR, PRE_S))
        trials.append(cit.from_answer(it, a))
        levels.append(snr_check(x[: int(0.25 * SR)], x[int(a.onset * SR) : int(a.offset * SR)]) if a is not None else float("nan"))
        if pause:
            time.sleep(float(rng.uniform(*pause)))
    ranking = cit.rank_items(trials, seed=seed)
    chosen = pick() if pick else None
    result = cit.compare(trials, chosen, seed=seed) if chosen in items else None
    explanation = explain(clips, chosen, seed=seed) if (do_explain and result) else None
    ok = [lv for lv, t in zip(levels, trials, strict=True) if not t.excluded and lv == lv]
    snr = float(np.median(ok)) if ok else float("nan")
    clips.clear()
    return Report(trials, ranking, result, explanation, snr)


def print_report(rep, out=None, saved=None):
    w = lambda s="": print(s, file=out or sys.stdout)
    w()
    w(f"Recording level: the voice sat about {rep.snr_db:.0f} dB above the background.")
    if rep.snr_db == rep.snr_db and rep.snr_db < MIN_SNR_DB:
        w(f"That is below {MIN_SNR_DB:.0f} dB, where AYL's timing was checked. Treat the numbers below as unreliable.")
    w()
    w("Items in order of how much later the answers to them began, against the other items (d):")
    for it, d in rep.ranking:
        w(f"  {it:>8}  {d:+.2f}")
    if rep.result is None:
        w()
        w("No chosen item was entered, so only the order above is shown.")
    else:
        w()
        w(cit.describe(rep.result))
        if rep.explanation:
            e = rep.explanation
            w()
            w("What carries the time difference (d on the scale before the edit):")
            w(f"  as measured {e['before']['latency']:+.2f}, timing reset {e['after']['timing']['latency']:+.2f}, "
              f"pitch moved {e['after']['pitch']['latency']:+.2f}, noise added {e['after']['noise']['latency']:+.2f}")
            w(f"  pitch difference: as measured {e['before']['f0_st']:+.2f}, pitch moved {e['after']['pitch']['f0_st']:+.2f}")
    w()
    if saved:
        w(f"Only the numbers you asked for are written, to {saved}. No audio and no transcript.")
    else:
        w("Nothing from this session was saved.")


def summary_numbers(rep):
    """Numbers only: no audio, no transcript, no item names beyond the list the person chose."""
    d = dict(snr_db=rep.snr_db, ranking=rep.ranking, answers=len(rep.trials), excluded=sum(1 for t in rep.trials if t.excluded))
    if rep.result:
        d["differences"] = [dict(measure=x.measure, d=x.d, ci=list(x.ci), p_one_sided=x.p_one_sided, n_item=x.n_item, n_others=x.n_others)
                            for x in rep.result.differences]
    return d


def card_test(rounds=20, seed=None, device=None, do_explain=True, summary_out=None, items=CARDS, inp=input, mic_cmd=None, pause=(0.8, 1.5)):
    seed = int(time.time()) if seed is None else seed
    print("AYL card test. A research tool: it measures timing and voice, and it never says whether you lied.")
    print(f"Pick one of these in your head and keep it to yourself: {', '.join(items)}.")
    print(CONSENT)
    if inp("\nType yes to confirm this is your own voice, or that the speaker gave written consent: ").strip().lower() != "yes":
        print("Stopped. Nothing was recorded.")
        return None
    saving = f" Only numbers will be written, to {summary_out}." if summary_out else " Nothing is saved."
    print("For every question, answer out loud with one word: no. Use a headset if you can." + saving)
    inp("Press Enter when you have picked one. ")
    mic = Microphone(device, cmd=mic_cmd)
    try:
        time.sleep(1.0)

        def ask(it):
            q = mic.now()
            mic.forget(q - int(PRE_S * SR))
            print(f"\n   Was it the {it}?", flush=True)
            return q

        def pick():
            c = inp("\nDone. Which one did you pick? Type it, or press Enter to skip: ").strip().lower()
            return c or None

        rep = run_session(ask, mic.take, items=items, rounds=rounds, seed=seed, pick=pick, do_explain=do_explain, pause=pause)
    finally:
        mic.close()
    print_report(rep, saved=summary_out)
    if summary_out:
        with open(summary_out, "w") as f:
            json.dump(summary_numbers(rep), f, indent=1, default=float)
    return rep
