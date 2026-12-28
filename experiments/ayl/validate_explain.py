"""Positive controls for AYL's explanations: a planted latency effect, a planted pitch effect and no effect.

Each edit should remove the effect it targets and leave the other in place. Results go to
experiments/results/ayl/explain.json with a provenance record.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import sessions

from ayl import explain

OUT = Path(__file__).resolve().parents[1] / "results/ayl"
SEED = 404
CASES = {"latency_200ms": dict(latency_shift=0.2), "pitch_2st": dict(pitch_shift_st=2.0), "none": dict()}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    res = {}
    for name, kw in CASES.items():
        rows = []
        for _ in range(n):
            clips = sessions.session(rng, rounds=12, **kw)
            e = explain.explain(clips, "three", seed=int(rng.integers(1 << 30)))
            top = [r[1] for r in e["influence"]]
            rows.append(dict(before=e["before"], after=e["after"], top5_influence_on_probe=sum(t == "three" for t in top)))
        agg = {}
        for stage in ["before", "timing", "pitch", "noise"]:
            for m in ["latency", "f0_st"]:
                vals = [r["before"][m] if stage == "before" else r["after"][stage][m] for r in rows]
                agg[f"{stage}_{m}_median_d"] = float(np.nanmedian(vals))
        agg["top5_influence_on_probe_mean"] = float(np.mean([r["top5_influence_on_probe"] for r in rows]))
        res[name] = dict(sessions=n, **agg)
        print(name, res[name], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "explain.json").write_text(json.dumps(dict(seed=SEED, rounds=12, items=sessions.ITEMS, cases=res), indent=1) + "\n")
    import importlib.metadata

    from ways.provenance import manifest

    (OUT / "provenance__explain.json").write_text(json.dumps(manifest(seeds=dict(rng=SEED), extra=dict(script="experiments/ayl/validate_explain.py", sessions=n,
        silero_vad=importlib.metadata.version("silero-vad"), wall_s=round(time.time() - t0, 1))), indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
