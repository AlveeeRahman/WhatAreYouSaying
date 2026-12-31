# WAYS study brief: report

Brief of 2026-12-25. Phase A was worked on `release/v1.0.0` up to the 1.0.0 merge, everything after it on `waysV2`. The step by step record with every
check line is `docs/dev/study-progress.md`. Check logs stay in `logs/study/` (not committed, they hold
machine paths), and each line below names the committed file that carries the result.

Every step has a final status. The ones not done in full come first.

## Steps, failures first

| step | status | commit and evidence |
|---|---|---|
| N3. References checked at their primary source | **done in part.** Four cited sources were not read: three because no copy could be reached, and the LibriSpeech paper, whose dataset page was read. Several others were read only in part (the status of each is in `paper/refs/references.md`). Holm 1979 is checked by its citation details only, no open copy could be reached. Grabisch and Roubens 1999 is closed (the publisher returned an error and Unpaywall lists no open copy), so the draft takes the interaction index from Grabisch, Marichal and Roubens 2000, read in part, and names the 1999 paper only as the origin of the axioms. Murofushi and Soneda 1993 is not read and is cited only as named in the 2000 paper | `paper/refs/references.md` (status per entry), `19ae1b8` |
| A5. Fresh clone of main, `make test` | **done by another route.** `git clone` is blocked in this session, so the fresh copy of main is `git archive d6c9171` into an empty folder. `make test` passed there (86) with `ways` 1.0.0 imported from that tree. GitHub records the merge commit under the account that ran `gh`, not the commit identity the brief set, because a merge made on GitHub takes the account's name | `logs/study/A5-main-test.log` (local, 86 passed), merge commit `d6c9171` |
| A4. README in main's style | done, with two hall-hunter findings kept on purpose: the Limitations line stays under the brief's rule against lists of known gaps or untested cases in public docs, and the CI badge stays with the header | `374e7e9`, figures by `experiments/readme_figures.py` |
| A1. Frozen clock, `make test-default-path` | done: 4 of 4 pass with every byte compared, `seconds` included | `b3db092`, `tests/test_default_path.py` |
| A2. Fix 3 described as a measurement | done, no change needed | `b3db092` |
| A3. Full check list at one head | done at `cea2a9a` | progress file, `logs/study/checks-A3/` (local) |
| A6. Branch deleted, release files rebuilt | done. Wheel sha256 `ac12086a20b5978e373fe86e425a4221b733afd971f52856767a89effe4e468d`, sdist `2ae0118e421c36e51ad1e4000061098f37846167e5296fd87af981f5112d6134`, in the draft release v1.0.0, no tag | `d6c9171` |
| B1. `waysV2` with the earlier text branch merged | done, all 8 text files present with the same blobs, the earlier text branch deleted | `b56e120` |
| B2. Study code outside the package | done. `git diff d6c9171 HEAD -- ways tests pyproject.toml` is empty | `892150d` |
| M1. Exact Shapley values and interactions | done | `paper/study/game.py`, `8547c0a` |
| M2. Delete, filler, mask | done, every test runs under each operator in its own Holm family | `game.py`, `6c7ecd5` |
| M3. Silence, matched noise, another utterance | done | `paper/study/rq1.py` |
| M4. Generated benchmark | done: 184 dev and 192 test recordings, split by speaker, same bytes on a rebuild | `paper/study/bench.py`, `981c851`, manifest `69cd82a` |
| M5. Length confound in text | done: length and position strata and covariate models fitted on dev, applied to test | `paper/study/tables_rq2.py`, `f4468af`, `1a59653` |
| M6. Source (c) in text | done | `paper/study/text.py`, `2b95c58` |
| S1. Pre-registration before any test result | done. Frozen at `58bf84c` (02:59 on 26 Dec), SHA-256 `19aec650879afa253e1b20290b34aa01b3591217a48e43480717e99e3ea326d7`. The first test result is `4577dda` (03:23) | `paper/prereg.md` |
| S2. RQ1 speech on the test split | done: all four Whisper models scored once from clean commits, AUROC and AP per class with 95% intervals over recordings. whisper-base and whisper-small had invented words in too few test recordings (4 and 3) for the tests, as the pre-registration allows | decodes `4577dda`, scores tiny `0b89844`, base `42f3d96`, small `a88e051`, large-v3 `959d4d7`, tables `0752ba0`, `paper/results/rq1/test/tables.md` |
| S5. Holm across the pre-registered tests | done: one family of 38 runnable tests over both questions, 26 hold at 0.05, every test listed in Appendix A of the draft | `0752ba0`, `70f39c1`, `paper/results/tests__test.json` |
| N1. Paper checklist | done: all 16 items of the 2026 checklist answered, every pointer checked | `fd0362f`, `paper/checklist.md` |
| N2. Draft and claims ledger | done: abstract, method, setup, results, limitations, broader impact, 431 cited numbers and no typed digit. The ledger's file lines were wrong for paths through lists, fixed | `b503f4d`, `fd0362f`, `644fc42`, `paper/draft.md`, `paper/claims_ledger.md` |
| N4. Anonymised zip and scan log | done. 160 files built from `f8a0362`, every pattern found in 0 files, not uploaded. Rebuilt from `5f1b0b3` on 2026-12-27 after the renames: 159 files, clean. `paper/reproduce.sh` inside an extracted copy rebuilt every table, figure and the draft from the committed results, byte-identical. The scan list's personal strings now live outside the repository (see Follow-ups) | `78d9c12`, `f8a0362`, `paper/results/anon_scan.log` |
| S3. RQ2 text on the test split | done: both models on RAGTruth and HaluEval, scored once from clean commits | `6ab92dd`, `559d254`, `2286364`, `bc4b2e1`, tables and tests `1a59653` |
| S4. Deletion and insertion curves, randomisation check | done, pass rule committed before the runs | `2c36630`, `22d3d07`, `c5a0e65`, `paper/results/sanity/tables.md` |
| S6. `paper/reproduce.sh` byte-identical in a clean environment | done. In a fresh Python 3.12.3 venv of `paper/requirements.txt`, every file under `paper/results` and `paper/figures`, the draft and the ledger rebuilt byte-identical at `daf67d3`, the last change to `paper/`. Every result file has its provenance, `code_dirty` false, and the GPU hours are summed | `paper/reproduce_clean.sh`, `0e5d9cf`, `logs/study/reproduce-clean-4.log` (local), `paper/results/compute.json` |
| G1. This report, hall-hunter, comparison with the brief | done. hall-hunter ran twice on the draft and this report, each time by a separate agent given the files and the result files: 20 findings, then 6 on the changes, none a wrong number, all fixed. One needed code (AP intervals) | `bf20681`, `078129a`, `daf67d3`, progress file G1 |

## What the study shows

Speech. On the test split, 19 of the 30 speech tests that the data allowed held after Holm (26 of 38 over both
studies, in one family). The results differ a lot by class.

Spoken words are the reference class. They keep a clear share of audio support and a large interaction between the
audio and the earlier words, but by leave-one-out the earlier words have the largest rise for most of them (9,436 of
10,580 sampled spoken words for whisper-large-v3). Invented words go the same way (144 of 167), so the pre-registered
reading carried over from 1.0.0, "largest source wins", does not separate spoken from invented words, as the pilot
already suggested.

Invented words are the case the method was built for, and the result is negative on its main test. For
whisper-large-v3 (167 invented words in 21 recordings) the audio support reached an AUROC of 0.890 [0.841, 0.927],
below surprisal (0.929) and entropy (0.940), so H1 and H2 failed. It still added to a model of the five baselines
(H3, +0.034 [0.012, 0.064], held). whisper-tiny invented words in only 8 recordings. There the audio support reached
0.983 against 0.794 for surprisal, but none of its three tests held after Holm. whisper-base and whisper-small
invented words in too few recordings to test.

Looped words are the clearest result. The audio support separated them from spoken words in all four models
(0.979 for whisper-large-v3, against 0.687 for surprisal), and H1 and H2 held in all four. Whisper's compression
ratio comes close (0.973 for whisper-large-v3) and was slightly ahead of the audio support in whisper-tiny and
whisper-base, where H2 held only because of its margin. H3, a gain over the five
baselines together, held in whisper-base and whisper-large-v3 only.

Copied words come out like loops on H1, which held in all four models (0.948 against 0.509 for surprisal in
whisper-large-v3). H2 held only in whisper-small. The compression ratio was the best baseline for copies in every model. In
whisper-tiny and whisper-large-v3 the audio support was above it (0.948 against 0.932 in whisper-large-v3) but the
interval of the difference included zero, and in whisper-base the compression ratio was ahead. H3 held in whisper-tiny, base and small, not in whisper-large-v3.

How the audio or text is taken away changes little. The filler and the mask act on text only, so in speech they
cannot change the audio support or the tests' statistics. The speech tests' Holm-adjusted p-values still move
with the text tests in the same family, and no conclusion changed, speech or text, under either. Matched noise in place of silence changes one conclusion (whisper-tiny's H3 for invented words
holds). Audio from another utterance changes four, each from holding to failing. Source: `paper/results/tests__test.json`,
`paper/results/rq1/test/tables.md`, Appendix A of `paper/draft.md`.

Text (text). On RAGTruth, adding the passages' support to a model of word position and answer length raised the
word-level AUROC for both Qwen3-4B (0.663 to 0.689) and Phi-4-mini (0.663 to 0.712), and it also beat the same model
with surprisal in place of the passages' support. Those four tests held after Holm. For whole answers the gain was
larger but less certain. For Qwen3-4B it went from 0.697 to 0.743 with an interval from 0.007 to 0.084, and this is
the one text test that failed after Holm (raw p 0.0123, adjusted 0.111). For Phi-4-mini it went to 0.762 and held. On HaluEval, answer length alone already reaches
0.973, and the passages' support adds about 0.01. The same differences hold under every way of taking the passages
away. Token entropy, which the pre-registration does not test, does about as well as the passages' support once the
same covariates are in the model, so the text results show a real but modest signal and not a better detector than
the model's own uncertainty. Source: `paper/results/rq2/test/tests.json` and `tables.md`.

## Choices, and why

The sixteen choices of the progress file's log apply here, each with its choice number. In short:

1. The progress file started on `release/v1.0.0` and left it before the final checks (choices 1 and 6).
2. Check logs stay out of the repository because they hold machine paths (choice 2).
3. The clock is frozen inside the test process only, by a copy of `time` given to `ways.attribution` (choice 3).
4. `--prev-text-auto` is described as an approximation, because its text matched the long-form run in 4 of 8 windows (choice 4).
5. The default figure's LayoutError on a crowded clip is left as on main, a follow-up like the 9 ms erasure bug (choice 5).
6. The draft release now targets the merge commit, because GitHub would not edit it once its branch was gone (choice 7).
7. The dev split paused for 47 minutes for a tester's two windows, analysed outside the repository (choice 8).
8. The RQ1 primary score is the audio's leave-one-out rise, chosen on dev before the freeze (choice 9).
9. The sanity checks run on dev only, with their pass rule committed first (choice 10).
10. The draft is rendered from cited numbers, and the renderer lists any typed digit, of which there are none (choice 11).
11. One Holm family over both questions, and the likelihood-ratio test replaced by the held-out AUROC difference (choice 12).
12. The RQ1 hypotheses stayed as drafted after large-v3's dev results went against the score for invented words (choice 13).
13. The HaluEval answer-level test stayed as written after length alone reached 0.981 on dev (choice 14).
14. Appendix A's row labels are cited test ids, so they cannot drift from their numbers (choice 15).
15. The compute total counts the runs behind the results, and the draft says the project used more (choice 16).

## Follow-ups

- The 9 ms erasure bug stays as it is, untouched by this work.
- The default figure's LayoutError on a crowded clip (choice 5).
- The next call for papers is not out yet. The checklist follows the latest published one and should be checked again when
  the next one appears.
- On 2026-12-27 the branch became `waysV2` and the study's files and folders got generic names. No result changed.
- Commit `bd00e35` put personal strings (people, accounts, an email domain, machine and course names) into the scan
  list of `paper/make_anon_zip.sh`. They are out of the repository's files since `78d9c12` and are read from a local file
  now, but the pushed history of `waysV2` still holds them. Removing them needs a history rewrite and a
  force-push, which the brief rules out, so that is the maintainer's decision.

## Compared with the brief

Each point of the brief, in its order, with what was done. Anything not done as written says why.

Section 0, how each loop runs. Done: the progress file lists every step of sections 2 to 6, each result is logged
with its commit, every commit except the GitHub merge commit `d6c9171` is by the brief's commit identity and pushed, and the loop ended only in a state the brief allows.

Section 1, the maintainer's decisions.
- Frozen clock, package unchanged, every byte compared: done (A1).
- "Largest source wins" kept as the pre-registered reading, reported as not separating spoken from invented
  words, nothing tuned on the three recordings: done. It failed again on the test split (section 4.1 of the draft).
- Fix 3 ships as an opt-in measurement, described as one: done (A2).

Section 2, Phase A.
- A1 to A4 and A6: done. In A4, two hall-hunter findings were kept on purpose, as the steps table says.
- A5: done by another route. `git clone` is blocked here, so the fresh copy of main came from `git archive`. The
  merge commit carries the name of the account that ran `gh`, because GitHub writes merges under that account.

Section 3, Phase B: B1 and B2 done, no other branch created, `docs/social-preview` untouched.

Section 4, method fixes: M1 to M6 done. In M4 the brief lists dropped words with the four classes. Here
"dropped" means words the decoder wrote and the long-form logic then cut, as the design fixed before the study.
They are labelled but not tested, because the pre-registered tests compare invented, looped and copied words with
spoken ones.

Section 5, the study.
- S1: done, the pre-registration was committed 24 minutes before the first test result.
- S2: done. Average precision came without an interval until the hall-hunter pass found it. The interval was
  added from the same committed scores, with the same resamples, and no test-split model run was repeated.
- S3: done. RAGTruth's licence file says MIT, HaluEval's says MIT, both models are open and not gated, and nothing
  needed a sign-in, so nothing was skipped.
- S4 and S5: done. Every pre-registered test is in Appendix A of the draft, failures included.
- S6: done. Byte-identical in a clean environment at the final state of `paper/`.

Section 6, paper readiness.
- N1: done on the 2026 checklist. The 2027 call is not out (checked 2026-12-26).
- N2: done.
- N3: done in part. Three cited sources could not be read (see the steps table).
- N4: done. The archive is clean, rebuilds every table inside itself, and was not uploaded.

Section 7, done gate: see the gate printed at the end of the loop.

Section 8, stop rules. None was hit. No step needed a token, key, sign-in or terms. The default path matched main
byte for byte. The package's default output did not change. No other process needed the GPU, and only our own runs
held it. No test-split result was run again after it was seen. The AP intervals and the table fixes after the audit
recompute summaries from the committed test scores and run no model.

Section 9, rules. Kept: one author on every commit except that merge commit (see A5), only the two named branches, one change to main, no Actions,
no token read or logged, one GPU run at a time, public docs in plain English with no em dashes or semicolons, the
9 ms erasure bug untouched, the two users not named, other local projects not touched.
