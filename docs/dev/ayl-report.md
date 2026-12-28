# AYL build: report

Brief of 2026-12-27: build, test and validate AYL on `waysV2` from `research/ayl/voice-design.md`. Every number below
comes from a result file in `experiments/results/ayl/`, each with a provenance record whose `code_dirty` is false.
`experiments/ayl/run_all.sh` rebuilds them all, and a rerun of the held-out measurement check gave a byte-identical
file.

## Steps, failures first

| Step | Status | Commit | Evidence |
|---|---|---|---|
| 6. Audit of the Real-life Trial set | done, and both pre-registered positive controls failed (see below) | prereg `7850e11`, script `cd30181`, results `852ef3f` | `audit.json`, `audit_sensitivity.json` and `audit_diagnostics.json` (both exploratory) |
| 1. Package skeleton | done. `ayl` package and command, optional extra `[ayl]`. `make test` passed with 88 tests, and the default-path test passed 4 of 4 with the GPU visible, so the output of `ways` is unchanged | `aa2dca4` | local logs `ayl-step1-test.log`, `ayl-step1-default-path-gpu.log` |
| 2. Measurement layer | done, validated on audio with known ground truth | `aa2dca4`, `5394d11`, `d686ed4` | `measures__dev.json` (settings chosen here), `measures__test.json` (run once to report, then rebuilt twice from later commits as a reproducibility check, with the same result each time) |
| 3. Protocol and scoring | done, calibrated on simulated sessions | `5394d11`, `2cc2020` | `scoring.json`, `tests/ayl/test_cit.py` |
| 4. Explanation layer | done, positive controls pass | `2cc2020`, `852ef3f` | `explain.json` |
| 5. Card-test runner | done, validated end to end on a simulated microphone. The live run is yours to do | `2cc2020`, `9a9d062` | `runner.json`, `tests/ayl/test_live.py` |
| 7. Research checks | done. Four checks for the design, then the docs' citations checked at their primary sources | `2fdbcb6`, `6c5c074`, `24c6937` | `research/notes/`, `verified-citations.md` |
| 8. Docs | done. Docs build with 0 problems over 25 pages (local log `ayl-docs-build.log`). Fact-check result in the section below | `77cc20c` | `docs-src/ayl.md`, the README section |
| 9. This report | done | this commit | this file |

## Results

Measurement, held-out seed, 40 items in each of 16 conditions:

* Every answer was found in every condition.
* At 20 dB of signal over noise or better, the within-session spread of onset errors is at most 7.3 ms (95th
  percentile) with no codec, MP3 64k, Opus 24k or 8 kHz phone audio. At 10 dB it is 19.5 to 55.9 ms.
* MP3 adds a constant delay of 67 to 72 ms. It cancels within a session.
* Pitch error is a median of 5.1 to 6.2 cents.
* Filled pauses: 18 of 20 found, with 0 false alarms in 20 answers without one.

Scoring, 400 sessions with no effect and 150 per planted effect:

* With no effect, 4.75 to 6 percent of sessions are flagged at the 5 percent level.
* A 150 ms delay is flagged in 54, 87 and 97 percent of sessions with 10, 20 and 30 rounds.

Explanations, 10 sessions per case, d on the scale before the edit:

| Planted | As measured | Timing reset | Pitch moved |
|---|---|---|---|
| 200 ms delay | 0.87 | 0.00 | 0.90 |
| 2-semitone rise, read on pitch | 0.53 | 0.74 | -0.06 |

Runner on a simulated microphone, 15 sessions of 20 rounds each:

* A planted 150 ms delay is flagged in 13 of 15 sessions, and no effect in 0 of 15.
* Median timing error is 3.4 ms, 95th percentile 4.2 ms.
* No write guard runs in `validate_runner.py`. The privacy guard is in `tests/ayl/test_live.py`. It runs one session through the runner and the full card test through the microphone reader, fed by a fake audio process, and fails on a file write through `open`, NumPy, soundfile or wave, or on a network socket. A separate test checks that `--summary-out` writes only numbers.

Audit (121 clips, 33 case groups), AUROC with 95 percent intervals from resampling cases:

* Voice classifier: 0.573 (0.476 to 0.715). Words: 0.643 (0.546 to 0.751). Fused: 0.593 (0.493 to 0.744).
  Recording channel alone: 0.378 (0.214 to 0.521).
* Erasing pitch costs the voice classifier 0.206 (0.097 to 0.333). Timing, loudness and filled pauses cost nothing
  measurable. Erasing the filler words costs the words classifier 0.003 (minus 0.035 to 0.029).
* The hum control failed. The hum raised the noise floor of these recordings by a median of 0.6 dB only, and the
  channel classifier stayed at 0.485.
* The word control failed. A token added to every deceptive transcript lifted the words classifier only to 0.720.
  In the exploratory follow-up it reached 0.742 even with regularisation weakened 100 times, and 0.62 to 0.93
  within single folds. With about 100 training transcripts and thousands of word features, even a perfect planted
  cue does not dominate.
* So the audit cannot rule out shortcuts it did not find. The voice classifier was not above chance, so there is no
  edge to explain. Erasing absolute pitch moved its score the most, but absolute pitch differs between speakers and
  with sex, so this reads as a speaker effect at most, not a vocal cue.

## Fact-check

hall-hunter ran on the docs page, the README section, this report and the design, against the code, the tests, the
result files and git. Every number matched its result file. Twelve findings were fixed in `9bc1f90` and the commit
after it:

* Code. An unvoiced region could count as a filled pause. Filled pauses were measured but not reported. A missing
  `arecord` gave a raw error. The runner printed "Nothing was saved" even when `--summary-out` wrote a file.
* Tests. The privacy guard now covers the full card-test path and `--summary-out`.
* Wording. The privacy claim now says what the tests cover. The audit no longer says the voice classifier rested
  on pitch. The timing check now says which audio it used. The simulations now name their assumed answer times.
  The reaction-time figure is described as pooled over all reaction-time tasks. The pre-registration has a dated
  note for its departures. The design has a status note.

## Choices and their reasons

1. AYL is its own package beside `ways`, with an optional extra. That leaves the default output of `ways` untouched.
2. Microphone audio comes through `arecord` into memory, not through a recording library. That adds no dependency
   and writes nothing to disk.
3. The onset is refined on the waveform after Silero VAD. Whisper's word times run early, and VAD frames are 32 ms.
4. Settings were chosen on the dev seed only. That changed one thing, the onset point, which moved from the start
   of the energy window to its centre. The test seed was scored once with those settings, and later rebuilt from newer
   commits only to check that the result does not change.
5. Validation reports the spread within a session as well as the absolute error. The test compares answers within
   one session, so a constant shift such as MP3's delay does not matter there.
6. Explanations divide by the spread before the edit. Dividing by the spread after a timing reset, which is near
   zero, made the first version blow up. A one-session trial run caught this before any result was kept.
7. Clips in the audit are grouped by the case named in the dataset's README, hashed on reading. No speaker or face
   model runs on the data. One clip has no README entry and forms its own group, which gives 33 groups where the
   pre-registration expected 32.
8. The EU rules are left out of the docs at your request. The US Employee Polygraph Protection Act note stays.

## Compared with the brief, line by line

* Steps 1 to 9 are done as listed above.
* The privacy rules hold:
  * Nothing is written by default. The privacy tests cover the runner and the full card-test path, as described above.
    The pitch library, librosa, may keep a compiled-code cache in its own install folder.
  * The trial set stays in an ignored cache, and its names are never stored.
  * No speaker-identity model is run.
* The reproducibility rules hold:
  * Every result file has a provenance record with `code_dirty` false.
  * Seeds are fixed, and `run_all.sh` rebuilds everything.
  * The package's dependency is Silero VAD (MIT), alongside numpy, scipy and librosa that WAYS already uses.
    Nothing GPL or non-commercial is shipped.
* Not done:
  * The live Stage 0 run needs your microphone and your voice, so it is yours to do.
  * The effect size under countermeasures from the reaction-time meta-analysis could not be checked at its primary
    source, so the docs quote only the abstract's sentence.
  * Stage 1, the study with other people, is outside this brief.
