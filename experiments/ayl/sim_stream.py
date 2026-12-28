"""A simulated microphone: after each question, real read speech starts at a drawn latency, with noise in between."""

import numpy as np
import sessions
import synth

SR = 16000


class SimStream:
    def __init__(self, rng, probe=None, latency_shift=0.0, snr=30, rounds=20):
        self.rng = rng
        self.probe = probe
        self.shift = latency_shift
        self.snr = snr
        self.cuts = sessions.speaker_cuts(rng, SR, rounds * len(sessions.ITEMS))
        self.k = 0
        self.audio = np.zeros(0, np.float32)
        self.pos = int(0.5 * SR)
        self.true = []

    def ask(self, item):
        q = self.pos
        lat = float(np.exp(self.rng.normal(np.log(0.8), 0.25))) + (self.shift if item == self.probe else 0.0)
        seg = self.cuts[self.k % len(self.cuts)]
        self.k += 1
        x = synth.place([(lat, seg)], 3.6, SR, self.snr, self.rng)
        need = q + len(x)
        if len(self.audio) < need:
            self.audio = np.concatenate([self.audio, np.zeros(need - len(self.audio), np.float32)])
        self.audio[q : q + len(x)] += x
        self.true.append((item, lat))
        self.pos = q + int(3.4 * SR)
        return q

    def capture(self, start, end):
        if len(self.audio) < end:
            self.audio = np.concatenate([self.audio, np.zeros(end - len(self.audio), np.float32)])
        return self.audio[max(0, start) : end].copy()
