"""A spoken concealed-information test: the question order, and the within-person comparison of answers.

Every answer is the same word ("no"), so the words are fixed by design and any difference sits in timing and voice.
The scoring compares one person's answers to one item with the same person's answers to the matched items.
It reports differences with intervals. It never says whether anyone lied.
"""

from dataclasses import dataclass, field

import numpy as np

MEASURES = ("latency", "duration", "f0_st", "loudness_db")
PRIMARY = "latency"
MIN_LATENCY = 0.15
MAX_LATENCY = 5.0
RULE = (
    "Fixed before any data: the primary measure is onset latency, and the headline number is its standardised "
    "difference between the chosen item and the matched items. Duration, pitch and loudness are reported beside it "
    "and never combined with it."
)


def schedule(items, rounds, seed):
    """Each round asks about every item once, in a new random order, and never repeats an item across a round break."""
    rng = np.random.default_rng(seed)
    order = []
    for _ in range(rounds):
        while True:
            r = list(rng.permutation(len(items)))
            if not order or r[0] != order[-1]:
                break
        order.extend(r)
    return [items[i] for i in order]


@dataclass
class Trial:
    item: str
    latency: float | None
    duration: float | None
    f0_hz: float | None
    loudness_db: float | None
    excluded: str | None = None
    filled_pauses: int = 0


def from_answer(item, answer):
    if answer is None:
        return Trial(item, None, None, None, None, excluded="no voice after the question")
    t = Trial(item, answer.latency, answer.duration, answer.f0_hz, answer.loudness_db, filled_pauses=answer.filled_pause_candidates)
    if answer.latency < MIN_LATENCY:
        t.excluded = "voice began too soon after the question"
    elif answer.latency > MAX_LATENCY:
        t.excluded = "voice began too late"
    return t


def _values(trials):
    ok = [t for t in trials if t.excluded is None]
    f0 = np.array([t.f0_hz if t.f0_hz and t.f0_hz == t.f0_hz else np.nan for t in ok], dtype=float)
    med_f0 = np.nanmedian(f0) if np.isfinite(f0).any() else np.nan
    loud = np.array([t.loudness_db for t in ok], dtype=float)
    return ok, {
        "latency": np.array([t.latency for t in ok], dtype=float),
        "duration": np.array([t.duration for t in ok], dtype=float),
        "f0_st": 12 * np.log2(f0 / med_f0),
        "loudness_db": loud - np.nanmedian(loud),
    }


def _d(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sd = np.std(b, ddof=1)
    return float((np.mean(a) - np.mean(b)) / sd) if sd > 0 else np.nan


@dataclass
class Difference:
    measure: str
    item: str
    n_item: int
    n_others: int
    mean_item: float
    mean_others: float
    d: float
    ci: tuple
    p_one_sided: float


@dataclass
class Result:
    item: str
    differences: list
    excluded: list
    ranking: list = field(default_factory=list)
    filled_pauses: tuple = (0, 0, 0, 0)
    rule: str = RULE

    def primary(self):
        return next(x for x in self.differences if x.measure == PRIMARY)


def compare(trials, item, boot=2000, perm=5000, seed=0):
    """Standardised differences between the answers to item and the answers to every other item."""
    ok, vals = _values(trials)
    lab = np.array([t.item == item for t in ok], dtype=bool)
    rng = np.random.default_rng(seed)
    out = []
    for m in MEASURES:
        v = vals[m]
        a, b = v[lab], v[~lab]
        d = _d(a, b)
        bs = []
        ia, ib = np.where(lab)[0], np.where(~lab)[0]
        for _ in range(boot if len(ia) and len(ib) else 0):
            bs.append(_d(v[rng.choice(ia, len(ia))], v[rng.choice(ib, len(ib))]))
        bs = np.array(bs)
        bs = bs[np.isfinite(bs)]
        ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) else (np.nan, np.nan)
        hits = 0
        for _ in range(perm if len(ia) and len(ib) else 0):
            s = rng.permutation(lab)
            dp = _d(v[s], v[~s])
            hits += bool(np.isfinite(dp) and np.isfinite(d) and dp >= d)
        out.append(Difference(m, item, int(np.isfinite(a).sum()), int(np.isfinite(b).sum()),
                              float(np.nanmean(a)) if len(a) else np.nan, float(np.nanmean(b)) if len(b) else np.nan,
                              d, ci, (1 + hits) / (1 + perm)))
    excluded = [(t.item, t.excluded) for t in trials if t.excluded]
    fp = (sum(t.filled_pauses for t in ok if t.item == item), int(lab.sum()), sum(t.filled_pauses for t in ok if t.item != item), int((~lab).sum()))
    return Result(item, out, excluded, filled_pauses=fp)


def rank_items(trials, seed=0):
    """For each item, the primary difference against all other items, without knowing which item is the chosen one."""
    items = sorted({t.item for t in trials})
    rows = []
    for it in items:
        r = compare(trials, it, boot=0, perm=0, seed=seed)
        rows.append((it, r.primary().d))
    return sorted(rows, key=lambda x: -(x[1] if x[1] == x[1] else -1e9))


def base_rate(sensitivity, specificity, prevalence):
    """Share of flagged statements that are lies, for a detector with this sensitivity and specificity."""
    tp = sensitivity * prevalence
    fp = (1 - specificity) * (1 - prevalence)
    return tp / (tp + fp) if tp + fp else float("nan")


BASE_RATE_NOTE = (
    "Base rates matter. A detector that is right 70 percent of the time on lies and on truths, used where one "
    f"statement in ten is a lie, flags mostly honest statements: only {100 * base_rate(0.7, 0.7, 0.1):.0f} percent "
    "of its flags are lies."
)


def describe(result, units=None):
    """Plain sentences about the differences. No sentence says that anyone lied or told the truth."""
    units = units or {"latency": ("ms", 1000), "duration": ("ms", 1000), "f0_st": ("semitones", 1), "loudness_db": ("dB", 1)}
    names = {"latency": "Time to the voice", "duration": "Answer length", "f0_st": "Pitch", "loudness_db": "Loudness"}
    lines = []
    for x in result.differences:
        u, k = units[x.measure]
        tag = " (primary)" if x.measure == PRIMARY else ""
        lines.append(
            f"{names[x.measure]}{tag}: answers to '{x.item}' {x.mean_item * k:.1f} {u} against {x.mean_others * k:.1f} {u} for the "
            f"other items, d = {x.d:.2f} (95% interval {x.ci[0]:.2f} to {x.ci[1]:.2f}, one-sided p = {x.p_one_sided:.3f}, "
            f"{x.n_item} and {x.n_others} answers)."
        )
    a, na, b, nb = result.filled_pauses
    lines.append(f"Filled-pause candidates: {a} in {na} answers to '{result.item}', {b} in {nb} answers to the other items (counted, not scored).")
    if result.excluded:
        lines.append(f"{len(result.excluded)} answers left out: " + "; ".join(sorted({e for _, e in result.excluded})) + ".")
    lines.append(
        "This compares one person's answers to one item with their own answers to matched items. A difference can come "
        "from recognising the item, from effort or from chance. It is not a finding that anyone lied."
    )
    lines.append(BASE_RATE_NOTE)
    return "\n".join(lines)
