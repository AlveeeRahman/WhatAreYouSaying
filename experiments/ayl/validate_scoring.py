"""Calibration and power of AYL's within-person comparison, on simulated sessions.

The latency model (log-normal, median 0.8 s, log-sd 0.25) is an assumption for the simulation, not a measurement.
The false-alarm rate of the permutation test does not depend on it, because the test only assumes that answers
can be swapped between items when there is no effect. Results go to experiments/results/ayl/scoring.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ayl import cit
from ayl.measure import Answer

ITEMS = ["one", "two", "three", "four", "five", "six"]
OUT = Path(__file__).resolve().parents[1] / "results/ayl"
SEED = 303


def session(rng, rounds, shift):
    trials = []
    for it in cit.schedule(ITEMS, rounds, int(rng.integers(1 << 30))):
        lat = float(np.exp(rng.normal(np.log(0.8), 0.25))) + (shift if it == "three" else 0.0)
        a = Answer(lat, lat + 0.35, float(rng.normal(0.35, 0.04)), lat, float(140 * 2 ** (rng.normal(0, 0.5) / 12)), 0.5, float(rng.normal(-25, 1.5)), 1, 0)
        trials.append(cit.from_answer(it, a))
    return trials


def main():
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    rows = []
    for rounds in (10, 20, 30):
        for shift_ms in (0, 50, 100, 150, 250):
            n = 400 if shift_ms == 0 else 150
            ps, cover, top = [], [], []
            for _ in range(n):
                tr = session(rng, rounds, shift_ms / 1000)
                r = cit.compare(tr, "three", boot=300, perm=1000, seed=int(rng.integers(1 << 30)))
                p = r.primary()
                ps.append(p.p_one_sided)
                cover.append(p.ci[0] > 0)
                top.append(cit.rank_items(tr)[0][0] == "three")
            ps = np.array(ps)
            rows.append(dict(rounds=rounds, shift_ms=shift_ms, sessions=n, flagged_at_05=float(np.mean(ps < 0.05)),
                             ci_above_zero=float(np.mean(cover)), chosen_item_ranked_first=float(np.mean(top))))
            print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scoring.json").write_text(json.dumps(dict(seed=SEED, items=ITEMS, latency_model="lognormal median 0.8 s, log-sd 0.25 (assumed)", rows=rows), indent=1) + "\n")
    from ways.provenance import manifest

    (OUT / "provenance__scoring.json").write_text(json.dumps(manifest(seeds=dict(rng=SEED), extra=dict(script="experiments/ayl/validate_scoring.py", wall_s=round(time.time() - t0, 1))), indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
