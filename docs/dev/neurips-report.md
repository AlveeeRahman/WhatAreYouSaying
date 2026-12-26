# WAYS NeurIPS brief: report

Brief of 2026-12-25, worked from `research/neurips` after the 1.0.0 merge. The step by step record with every
check line is `docs/dev/neurips-progress.md`. Check logs stay in `logs/neurips/` (not committed, they hold
machine paths), and each line below names the committed file that carries the result.

PENDING marks what waits on the whisper-large-v3 test scores. It is replaced before this report is called done.

## Steps, failures first

| step | status | commit and evidence |
|---|---|---|
| N3. References checked at their primary source | **done in part.** Three sources were not read in full. Holm 1979 is checked by its citation details only, no open copy could be reached. Grabisch and Roubens 1999 is closed (the publisher returned an error and Unpaywall lists no open copy), so the draft takes the interaction index from Grabisch, Marichal and Roubens 2000, read in part, and names the 1999 paper only as the origin of the axioms. Murofushi and Soneda 1993 is not read and is cited only as named in the 2000 paper | `paper/refs/references.md` (status per entry), `19ae1b8` |
| A5. Fresh clone of main, `make test` | **done by another route.** `git clone` is blocked in this session, so the fresh copy of main is `git archive d6c9171` into an empty folder. `make test` passed there (86) with `ways` 1.0.0 imported from that tree. GitHub records the merge commit under the account that ran `gh`, not Mr Pirate, because a merge made on GitHub takes the account's name | `logs/neurips/A5-main-test.log` (local), merge commit `d6c9171` |
| A4. README in main's style | done, with two hall-hunter findings kept on purpose: the Limitations line stays under the rule against lists of untested cases, and the CI badge stays with the header | `374e7e9`, figures by `experiments/readme_figures.py` |
| S2. RQ1 speech on the test split | PENDING (whisper-large-v3 scoring, started 07:44 on 26 Dec) | decodes `4577dda`, scores tiny `0b89844`, base `42f3d96`, small `a88e051` |
| S5. Holm across the pre-registered tests | PENDING (needs the RQ1 tests) | `paper/study/family.py`, output `paper/results/tests__test.json` |
| S6. `paper/reproduce.sh` byte-identical in a clean environment | PENDING (runs on the final results) | `paper/reproduce.sh`, `paper/reproduce_clean.sh` |
| N1. NeurIPS checklist | PENDING (items 1 and 8 wait for the final results) | `paper/checklist.md` |
| N2. Draft and claims ledger | PENDING (abstract and speech results) | `paper/draft.md`, `paper/claims_ledger.md`, source `paper/draft.src.md` |
| N4. Anonymised zip and scan log | PENDING (final build). Dry run on `99f2db8`: 133 files, 16 gzip members, clean | `paper/make_anon_zip.sh`, `paper/results/anon_scan.log` |
| A1. Frozen clock, `make test-default-path` | done: 4 of 4 pass with every byte compared, `seconds` included | `b3db092`, `tests/test_default_path.py` |
| A2. Fix 3 described as a measurement | done, no change needed | `b3db092` |
| A3. Full check list at one head | done at `cea2a9a` | progress file, `logs/neurips/checks-A3/` (local) |
| A6. Branch deleted, release files rebuilt | done. Wheel sha256 `ac12086a20b5978e373fe86e425a4221b733afd971f52856767a89effe4e468d`, sdist `2ae0118e421c36e51ad1e4000061098f37846167e5296fd87af981f5112d6134`, in the draft release v1.0.0, no tag | `d6c9171` |
| B1. `research/neurips` with `research/ayl` merged | done, all 8 ayl files present with the same blobs, `research/ayl` deleted | `b56e120` |
| B2. Study code outside the package | done. `git diff d6c9171 HEAD -- ways tests pyproject.toml` is empty | `892150d` |
| M1. Exact Shapley values and interactions | done | `paper/study/game.py`, `8547c0a` |
| M2. Delete, filler, mask | done, every test runs under each operator in its own Holm family | `game.py`, `6c7ecd5` |
| M3. Silence, matched noise, another utterance | done | `paper/study/rq1.py` |
| M4. Generated benchmark | done: 184 dev and 192 test recordings, split by speaker, same bytes on a rebuild | `paper/study/bench.py`, `981c851`, manifest `69cd82a` |
| M5. Length confound in ayl | done: length and position strata and covariate models fitted on dev, applied to test | `paper/study/tables_rq2.py`, `f4468af`, `1a59653` |
| M6. Source (c) in ayl | done | `paper/study/text.py`, `2b95c58` |
| S1. Pre-registration before any test result | done. Frozen at `58bf84c` (02:59 on 26 Dec), SHA-256 `19aec650879afa253e1b20290b34aa01b3591217a48e43480717e99e3ea326d7`. The first test result is `4577dda` (03:23) | `paper/prereg.md` |
| S3. RQ2 text on the test split | done: both models on RAGTruth and HaluEval, scored once from clean commits | `6ab92dd`, `559d254`, `2286364`, `bc4b2e1`, tables and tests `1a59653` |
| S4. Deletion and insertion curves, randomisation check | done, pass rule committed before the runs | `2c36630`, `22d3d07`, `c5a0e65`, `paper/results/sanity/tables.md` |
| G1. This report, hall-hunter, comparison with the brief | PENDING | this file |

## What the study shows

PENDING: speech, one paragraph per class (spoken, invented, looped, copied) from the test tables and the Holm family.

Text (ayl), before Holm. On RAGTruth, adding the passages' support to a model of word position and answer length
raised the word-level AUROC for both Qwen3-4B (0.663 to 0.689) and Phi-4-mini (0.663 to 0.712), and it also beat the
same model with surprisal in place of the passages' support. For whole answers the gain was larger but less certain,
0.697 to 0.743 for Qwen3-4B with an interval from 0.007 to 0.084. On HaluEval, answer length alone already reaches
0.973, and the passages' support adds about 0.01. The same differences hold under every way of taking the passages
away. Token entropy, which the pre-registration does not test, does about as well as the passages' support once the
same covariates are in the model, so the text results show a real but modest signal and not a better detector than
the model's own uncertainty. Source: `paper/results/rq2/test/tests.json` and `tables.md`.

## Choices, and why

The fourteen choices of the progress file's log, in the same order and with the same numbers, apply here. In short:

1. The progress file started on `release/v1.0.0` and left it before the final checks (choices 1 and 6).
2. Check logs stay out of the repository because they hold machine paths (choice 2).
3. The clock is frozen inside the test process only, by a copy of `time` given to `ways.attribution` (choice 3).
4. `--prev-text-auto` is described as an approximation, because its text matched the long-form run in 4 of 8 windows (choice 4).
5. The default figure's LayoutError on a crowded clip is left as on main, a follow-up like the 9 ms erasure bug (choice 5).
6. The draft release now targets the merge commit, because GitHub would not edit it once its branch was gone (choice 7).
7. The dev split paused for 47 minutes for a tester's two windows, analysed outside the repository (choice 8).
8. The RQ1 primary score is the audio's leave-one-out rise, chosen on dev before the freeze (choice 9).
9. The sanity checks run on dev only, with their pass rule committed first (choice 10).
10. The draft is rendered from cited numbers, and the renderer refuses a typed digit (choice 11).
11. One Holm family over both questions, and the likelihood-ratio test replaced by the held-out AUROC difference (choice 12).
12. The RQ1 hypotheses stayed as drafted after large-v3's dev results went against the score for invented words (choice 13).
13. The HaluEval answer-level test stayed as written after length alone reached 0.981 on dev (choice 14).

## Follow-ups

- The 9 ms erasure bug stays as it is, untouched by this work.
- The default figure's LayoutError on a crowded clip (choice 5).
- The NeurIPS 2027 call is not out yet. The checklist follows the 2026 one and should be checked again when it appears.

## Compared with the brief

PENDING: line by line, after the last step.
