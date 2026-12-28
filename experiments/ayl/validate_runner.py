"""End-to-end check of the card-test runner on a simulated microphone: a planted delay on the chosen card, and none.

Sessions go through ayl.live.run_session exactly as a live session does, with the microphone replaced by
real read speech placed at drawn latencies. Results go to experiments/results/ayl/runner.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import sim_stream

from ayl import live

OUT = Path(__file__).resolve().parents[1] / "results/ayl"
SEED = 606


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    rounds = 20
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    res = {}
    for name, shift in (("planted_150ms", 0.15), ("no_effect", 0.0)):
        flagged, first, errs = 0, 0, []
        for _ in range(n):
            s = sim_stream.SimStream(rng, probe="three", latency_shift=shift, rounds=rounds)
            rep = live.run_session(s.ask, s.capture, rounds=rounds, seed=int(rng.integers(1 << 30)), pick=lambda: "three", pause=None)
            flagged += rep.result.primary().p_one_sided < 0.05
            first += rep.ranking[0][0] == "three"
            errs += [t.latency - lat for t, (_, lat) in zip(rep.trials, s.true, strict=True) if t.latency is not None]
        e = np.abs(np.array(errs)) * 1000
        res[name] = dict(sessions=n, rounds=rounds, flagged_at_05=flagged / n, chosen_ranked_first=first / n,
                         latency_abs_error_median_ms=float(np.median(e)), latency_abs_error_p95_ms=float(np.percentile(e, 95)))
        print(name, res[name], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "runner.json").write_text(json.dumps(dict(seed=SEED, cases=res), indent=1) + "\n")
    import importlib.metadata

    from ways.provenance import manifest

    (OUT / "provenance__runner.json").write_text(json.dumps(manifest(seeds=dict(rng=SEED), extra=dict(script="experiments/ayl/validate_runner.py", sessions=n,
        silero_vad=importlib.metadata.version("silero-vad"), wall_s=round(time.time() - t0, 1))), indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
