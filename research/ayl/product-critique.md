# AYL: flaws, checks and fixes

Written 2026-12-30. A fresh-context reviewer read the code, docs, research notes, pre-registrations and result files
and ranked 20 flaws (`research/ayl/hostile-review.md`, unedited). The market review is `research/notes/ayl-market.md`.
This file records, for each flaw, whether it was checked independently, the fix, and its status. A flaw is closed only
with evidence: a commit, a test or a result file.

## Checked against the code and results

| # | Flaw (short) | Check | Fix | Status |
|---|---|---|---|---|
| 1 | No human has taken the test | True. All validation is synthetic or read speech | A real-speech null and power check on many repeats of "no" from the same speakers (an open, consented corpus), and the maintainer's own Stage 0 run. Neither makes it a validated test of people | open |
| 2 | The name promises lie detection, the output ranks items | The ranking is the concealed-information result, so it is a verdict about recognition, not about lying | Say so plainly in the output and docs ("which item your timing singled out, which can come from recognising it"). The name is the maintainer's choice | open, naming is the maintainer's decision |
| 3 | No targets, fillers or attention check | True. `ayl/live.py` asks only probe and irrelevant items | Add a target item answered "yes", as in the reaction-time CIT, with its answers excluded from the comparison, and report attention errors. Research the protocol first | open |
| 4 | The 3 s capture window cuts off slow answers | True. `WINDOW_S = 3.0` in `ayl/live.py`, while the cited spoken study's mean concealing answer is 2134 ms | Capture until the answer ends, up to 6 s, and test answers starting at 2.8 to 5 s | open |
| 5 | No consent step, California Penal Code 637.3 missing, EPPA understated | True for the docs and the API | A consent notice and confirmation before any run, a plain rule against screening employees or applicants, the California statute and the correct EPPA reading in the docs | open |
| 6 | The cue model learned editing traces, logged as passed | True. Real pitch AUROC 0.534, low-pass 60 Hz pause 0.835 and louder 0.809, pitch control 0.989 after normalisation | The progress log and report say the H1 rule was met only on planted cues and its meaning is contradicted by the real-speech and filtered checks. H1 enters the Holm family as a rule, which is stated | open |
| 7 | Bigger training after a failed lie test | True. H2 0.454, the whisper-large-v3 run continues by the maintainer's request | Report every result as it is. Whether a "final model" is shipped at all is the maintainer's decision. The docs keep saying AYL compares a person with themselves | maintainer's decision |
| 8 | Departures from the pre-registration without a note | Partly true. The appraisal section names the case as the permutation unit, the H2 rule names clip-label shuffles, and the code follows the H2 rule. A failed positive control was not labelled as the plan requires | A dated note: H2 and H5 are also judged by their case-level bootstrap bounds (H5 lower bound 0.560 stays above 0.5), the H2 null is uninterpretable because its pitch control failed its second criterion, and the channel null is uninterpretable because the hum manipulation failed | open |
| 9 | The earlier audit pools unbalanced folds | True by the reviewer's per-fold check | Report per-fold AUROCs beside pooled ones, and stop citing the audit as the design's reason without its failed controls | open |
| 10 | Voice adds error to a key-press test | Plausible, no comparison run | State it in the docs, and run the planned key-press comparison when people take part | open |
| 11 | Noise check false alarms on short answers | True. The speech level is read over the whole capture, including silence | Read the speech level over voiced frames only, and test short answers at a known level | open |
| 12 | Linux only, hard to install, no microphone check | True | A cross-platform microphone path, a microphone check before the session, a guard that tests for the missing dependency, and a shorter default session | open |
| 13 to 20 | Explanations, statistics, docs, small bugs, tests, ethics, small samples, packaging | See the review | Worked through after 1 to 12 | open |

## Where AYL is better, with evidence

Published nulls and failed controls, dated pre-registrations, fixed words, within-person comparison, local
processing with a test that the default path writes nothing and opens no connection, the base-rate warning in every
report, onset timing within 7.3 ms at 20 dB or better on synthetic audio, and explanations tested with planted effects.
None of this is evidence that AYL detects anything in people.
