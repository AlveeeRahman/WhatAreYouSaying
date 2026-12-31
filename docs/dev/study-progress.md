# Study brief: progress

One line per step of the brief of 2026-12-25 (sections 2 to 6). A step is ticked only when its named
check passed. Each ticked line gives the commit and the evidence file.

## Phase A: close WAYS 1.0.0 (`release/v1.0.0`)

- [x] A1. Frozen clock in `tests/test_default_path.py`, `make test-default-path` on CPU and GPU, white box and black box. Check: 4 of 4 pass with every byte compared.
  Done at `b3db092`: `4 passed, 95 deselected in 633.46s`, every output file and stdout byte for byte, `seconds` included. Evidence: `logs/study/A1-test-default-path.log` (local, not committed).
- [x] A2. README, CLI reference and PyPI long description say fix 3 measures, never that it detects a hallucination. Humanizer on every changed public paragraph.
  Done at `b3db092`, no change needed: no public text says word sources detect or prove anything, and the README says the numbers describe what the model relied on, not whether a word was said. Evidence: `logs/study/A2-wording.txt` (local).
- [x] A3. Full check list at one head: lint, `make test`, `make test-gpu`, `make test-default-path`, both clean-environment runs, the lowest-versions run, the wheel check, the docs build.
  Done at `cea2a9a` (clean tree), 13:06 to 13:25: lint passed, `make test` 85 passed, `make test-gpu` 10 passed, `make test-default-path` 4 passed (every byte),
  clean environment CPU 85 passed (16 claimed, 61 loaded, 84 versions), cu128 95 passed (64 loaded, 103 versions), lowest versions 95 passed and 4 skipped
  (no git history and no CUDA there), wheel: twine strict passed, the wheel alone 85 passed, no AADD, docs: 24 pages, 44 links, 0 problems.
  Evidence: `logs/study/checks-A3/` (local). The run rewrote the two clean-environment logs (test time only) and the docs bundle, committed next.
- [x] A4. README in main's style: header and badges, Contents line, a section per new feature (paragraph, centred figure with caption, commands, Python), the word sources figure from a committed script, "What I verified" part on the reproduction, PyPI claim fixed and install from GitHub, word sources in Status. Flags checked against `ways --help` and `ways explain --help`, humanizer, hall-hunter, `sh docs-src/build.sh`. Check: 0 docs problems, nothing left from hall-hunter.
  Done at `374e7e9` and the commit after it. Figures by `experiments/readme_figures.py` (word sources from the result file, same bytes twice, light run with
  whisper-tiny pinned, provenance `code_dirty` false). Every README flag is in the CLI help (`logs/study/A4-flagcheck.txt`). Docs build 0 problems.
  hall-hunter on the README (an independent agent): 1 major, 6 minor, all fixed in `374e7e9` except two kept on purpose: Limitations ("three small
  English models and 260 short clips") stays as it is under the standing rule, and the CI badge and sentence stay because the header stays and
  they mean test CI. Found on the way: the light-mode guide's own `--light --figure` stopped with a LayoutError, fixed behind `--light` (`999fadd`).

- [x] A5. Step A3 again at the final head, PR #14 body updated point by point, merged with `gh pr merge 14 --merge`. Check: main's head is the merge commit, `make test` passes in a fresh clone of main.
  Done. Checks at `cd376bf` (clean tree, 13:47 to 14:07): lint passed, `make test` 86, `make test-gpu` 10, `make test-default-path` 4 of 4 with every byte,
  clean environment CPU 86 (16 claimed, 61 loaded, 84 versions) and cu128 96 (64 loaded, 103 versions), lowest versions 96 passed and 4 skipped, the
  wheel alone 86, docs 24 pages and 0 problems. `61ac069` holds only the rewritten logs and docs bundle. PR #14 body updated point by point with the
  PyPI wording to switch to after the upload. The repo's own docs check on the PR passed. Merged with `gh pr merge 14 --merge`: main's head is the merge
  commit `d6c9171` (parents `a467fc8` and `61ac069`, same tree as `61ac069`). `make test` on main's committed tree: 86 passed, `ways` 1.0.0 imported
  from that tree. `git clone` is blocked in this session's auto mode, so the fresh copy is `git archive d6c9171` into an empty folder.
  GitHub records the merge commit under the account that ran `gh`, not the commit identity the brief set. Evidence: `logs/study/checks-A5/`, `A5-main-test.log` (local).
- [x] A6. `release/v1.0.0` deleted once merged, wheel and sdist rebuilt from the merge commit and swapped into the draft release v1.0.0, merge commit and both sha256 values posted.
  Done. `release/v1.0.0` was fully in main and is deleted on GitHub and here. Wheel and sdist rebuilt from `d6c9171` (twine strict passed, the wheel
  alone 86 tests, no AADD): `whatareyousaying-1.0.0-py3-none-any.whl` sha256 `ac12086a20b5978e373fe86e425a4221b733afd971f52856767a89effe4e468d`
  (77,110 bytes), `whatareyousaying-1.0.0.tar.gz` sha256 `2ae0118e421c36e51ad1e4000061098f37846167e5296fd87af981f5112d6134` (112,372 bytes), swapped
  into the draft release v1.0.0 with new notes. The draft targeted the deleted branch, so it now targets `d6c9171`. Still a draft, no tag on GitHub.
  The README's install line, run in a new venv, installs `whatareyousaying` 1.0.0 from GitHub and `ways --help` runs.
  Evidence: `logs/study/A6-wheel.log`, `A6-github-install.log` (local).

## Phase B setup (`waysV2`)

- [x] B1. `waysV2` from main after the merge, the earlier text branch merged into it with a merge commit, every text file checked, the earlier text branch deleted.
  Done. `waysV2` from main `d6c9171`, the earlier text branch (`93be026`) merged with a merge commit (`b56e120`). All 8 files that the earlier text branch
  added are here with the same blobs. This file came back from `ef8019c`.
- [x] B2. Study code under `paper/` and `experiments/`, anything in `ways` behind an opt-in, frozen-clock default-path test still passes.
  Standing rule. Study code goes in `paper/study/`, its tests in `paper/tests/`, so the package's test counts do not move. Ticked when the first study
  results exist with `ways/` unchanged since `d6c9171` (or the default-path test passing again after an opt-in change).
  Done: every dev and test result exists and `git diff d6c9171 HEAD -- ways tests pyproject.toml` is empty at `892150d`, so the default path is the
  one the frozen-clock test passed on. The study's own tests are 23 in `paper/tests/`.

## Method fixes

The design of all six is in `paper/design.md` (sections 2 to 6). A fix is ticked when its code runs on the dev split with a test.

- [x] M1. Exact Shapley values over the three sources (8 coalitions per word) with pairwise interactions, next to the raw per-source changes.
  Code `paper/study/game.py` (`8547c0a`, tests pass). Run on dev for all four Whisper sizes (`1cf4d6e`, `37eb248`, `c5a0e65`), test scoring under way.
  Dev, exploratory: the Shapley audio share separates made-up from spoken words less well than the leave-one-out d_A, because the
  audio and the earlier words interact strongly (I_AC around 9 nats on spoken words).
- [x] M2. Position sensitivity: delete, same-length neutral filler, attention mask. Report whether any conclusion changes.
  delete, filler and mask in `game.py`, run with M1. Dev AUROCs under each operator are in `paper/results/rq1/dev/tables.md`. Every pre-registered
  test runs again under each operator with its own Holm family (`6c7ecd5`), so whether a conclusion changes is read from `tests__test.json`.
- [x] M3. Audio baseline: silence, noise at a matched level, audio from another utterance.
  silence, matched pink noise and another speaker's recording in `rq1.py`, run with M1 on dev for all four sizes, tested with M2's variant families.
- [x] M4. Generated benchmark from CC BY LibriSpeech with synthetic noise, long pauses and bursts across fixed seeds, words labelled by alignment, dev and test split by speaker, test scored once.
  Done: `paper/study/bench.py`, built at `981c851`, manifest `69cd82a` (184 dev and 192 test recordings, same bytes on a
  rebuild). Dev decoded by all four models (`8547c0a`, `1cf4d6e`). Dev yields of invented words: tiny 175 in 7 recordings, base 174
  in 7, small 120 in 12, large-v3 283 in 27. The test split is untouched.
- [x] M5. text length confound: length-matched results and a logistic model with length and position as covariates.
  Code `paper/study/tables_rq2.py` (`cfe2e6d`): length and position strata and covariate models fitted on dev (`f4468af`), applied to test (`1a59653`).
- [x] M6. text source (c), the same three-source design as speech.
  Code `paper/study/text.py` (`2b95c58`): A passages, B question, C earlier answer tokens, the same operators. Tests pass. Run on dev and test for both models.

## Study, pre-registered

- [x] S1. `paper/prereg.md` written, hall-hunter run, committed, commit and file hash recorded before any test-split run.
  FROZEN at `58bf84c`, SHA-256 `19aec650879afa253e1b20290b34aa01b3591217a48e43480717e99e3ea326d7`. At that commit the test split held
  only the RQ2 item lists (`62d672f`), no decode and no score. The test chain refuses to start unless `paper/prereg.md` matches this hash.
  RQ1 sections drafted on dev. RQ2 sections (8 and 9), the joint Holm family (10) and the sanity rule (11) drafted and committed
  before any RQ2 score existed, with their test code (`tables_rq2.tests`, `family.py`), then frozen as above.
  hall-hunter pass on the draft: every claim checked against the code and the result files. One finding, section 7 promised
  the tests under every operator variant and the code ran the primary operators only. Fixed in `6c7ecd5`.
- [x] S2. RQ1 speech on the held-out split: whisper-tiny, base, small, large-v3 at pinned revisions, baselines (surprisal, entropy, average log-probability, no-speech probability, compression ratio), AUROC and AP per class with cluster-bootstrap 95% intervals over clips.
  Test decodes `4577dda`, test scores tiny `0b89844`, base `42f3d96`, small `a88e051`, all from clean commits after the freeze.
  whisper-large-v3 test scores `959d4d7` (from clean `2286364`, 07:44 to 14:45 on 26 Dec, `code_dirty` false, no replay
  mismatches, 7.02 GPU hours). Tables, AUROC and AP with 95% cluster-bootstrap intervals over recordings, in
  `paper/results/rq1/test/tables.md` and `tables.json`, tests in `tests.json`, figures `paper/figures/rq1_*__test.*` (`0752ba0`).
  whisper-base and whisper-small have invented words in fewer than 5 test recordings, so their invented tests are not testable,
  as the prereg says. Largest source wins (leave-one-out) gives earlier words for most spoken and invented words alike.
- [x] S3. RQ2 text: three-source design on RAG answers, RAGTruth only if its licence allows, one more dataset, two open model families, no gated access.
  Dev runs done for Qwen3-4B and Phi-4-mini on RAGTruth and HaluEval, all from clean commits (`f4af030`, `8752fe6`, `d8e8c96`,
  `f4468af`). Dev tables, strata and covariate models in `paper/results/rq2/dev/`. On HaluEval, log length alone gives AUROC 0.981 on dev.
  Test split scored once, all four runs from clean commits after the freeze (`6ab92dd`, `559d254`, `2286364`, `bc4b2e1`). Tables and
  the eight raw test p-values in `1a59653`. Every difference is positive with its interval above zero, under every operator. Entropy,
  not in the prereg, matches the passage support with the same covariates (exploratory). Holm in `0752ba0`, see S5.
- [x] S4. Deletion and insertion curves, model-randomisation sanity check (Adebayo et al. 2018, read first).
  Code `paper/study/sanity.py` (randomise, textmap, audiomap on whisper-base and dev data) and `paper/study/sanity_tables.py`
  (`2c36630`). The pass rule (Spearman below 0.5 once the whole decoder is re-initialised) was committed in `2c36630`, before
  any sanity run. Queued on the GPU behind the large-v3 dev scoring, then the RQ2 dev runs.
  Randomisation done (`c5a0e65`, `paper/results/sanity/tables.md`): every signed Spearman correlation is below 0.5 once the
  decoder is re-initialised (largest 0.134, for d_A), so every score passes. The checks did not store their wall time, so
  `6af744e` adds it and randomise and textmap are queued to run again after the RQ2 dev runs, with the outputs compared.
  Deletion and insertion curves done (`22d3d07`): ranked beats seeded random orders for both maps, earlier-text deletion area
  0.412 nats [0.214, 0.613], WAYS patch map 2.464 [2.250, 2.674], insertion areas negative with intervals below 0.
  Both reruns byte-identical to the first runs, and every sanity provenance now records its wall time (`509765e`, `e50258c`).
- [x] S5. Holm correction across the pre-registered tests, every result reported, exploratory work labelled.
  Holm over the one family of RQ1 and RQ2 in `paper/results/tests__test.json` (`0752ba0`): 26 of 38 tested hold at 0.05, six
  RQ1 tests not testable. Per variant: noise 20 of 30 hold with 1 conclusion changed, other 22 of 38 with 4 changed, filler and
  mask 26 of 38 with none changed. The draft reports every one: Appendix A of `paper/draft.md` lists all 44 tests with
  their id, difference, interval, raw and Holm p (`70f39c1`), and section 4 names each failure. Entropy is marked exploratory.
- [x] S6. `paper/reproduce.sh` regenerates every table and figure from committed raw results, provenance on every result file, total GPU hours recorded.
  Mechanism in place (`537a76f`): `paper/reproduce.sh` rebuilds every table, `--check` compares with HEAD byte for byte, and
  `paper/reproduce_clean.sh` runs that in a fresh venv of `paper/requirements.txt`. First check on the dev tables: byte-identical.
  Final results: clean checks at `fd0362f` and `d930b96` byte-identical, and at `daf67d3`, the last change to `paper/`, every file
  under `paper/results` and `paper/figures`, the draft and the ledger rebuilt byte-identical in a fresh Python 3.12.3 venv
  (`logs/study/reproduce-clean-4.log`, local). `--check` now names the commit it archived (`0e5d9cf`). Every result file's
  provenance has the code commit, `code_dirty` false, model revisions, seeds, versions, GPU and wall time. 23.1 GPU hours in
  `paper/results/compute.json`.

## Paper readiness

- [x] N1. `paper/checklist.md`: every item of the latest published conference checklist answered with a pointer to its evidence.
  Draft `paper/checklist.md`: all 16 items of the 2026 checklist answered with pointers, PENDING marks where a
  final result or the draft is needed. Licences and gating of the six models read from the Hub at their pinned commits:
  Whisper (four sizes) and Qwen3-4B Apache-2.0, Phi-4-mini-instruct MIT, none gated. No newer call yet.
  Items 2, 6 and 10 updated to the written sections (`4914af3`, `1db5e56`). Items 1 and 8 wait for the final results.
  Rechecked 2026-12-26 at 12:55: still no newer call.
  Items 1, 2 and 8 filled from the final results (`fd0362f`), no PENDING left, every file pointer checked to exist and
  every section pointer checked against `paper/draft.md`, `paper/prereg.md` and `paper/design.md`.
- [x] N2. `paper/draft.md` with a claims ledger covering every number.
  Renderer and ledger (`34d9482`), facts file (`9cee975`), method and setup sections (`fcbfc4c`): 18 numbers, all cited, none typed.
  Setup section 3.4 (text) with the RQ2 item counts in `facts.json`: 25 numbers, all cited, none typed.
  Results 4.1 and Appendix A (`70f39c1`), abstract (`b503f4d`), compute statement and results limits (`fd0362f`): 426
  numbers, all cited, 0 stray digits. Ledger file lines were wrong for paths through lists, fixed and every row checked
  (`644fc42`). hall-hunter on the final draft is under G1.
- [ ] N3. Every reference checked at its primary source and marked read in full or in part.
  Shapley 1953 read in full as RAND P-295 (`19ae1b8`). Grabisch and Roubens 1999 is closed (Springer 503, Unpaywall: no open
  copy), so the draft takes the interaction index from Grabisch, Marichal and Roubens 2000 (read in part) and names 1993 and 1999
  as the origin and the axioms. Holm 1979 checked by citation details only, no open copy reachable. Murofushi and Soneda 1993 not read.
  Left unticked on purpose: done in part. Four cited sources are unread (three with no reachable copy, and the LibriSpeech paper,
  whose dataset page was read), and the report lists this step first among the steps not done in full.
- [x] N4. `paper/make_anon_zip.sh`, the zip scanned for names, URLs, accounts and sites, scan log committed, nothing uploaded.
  Script in place (`bd00e35`), first scan clean (70 files). Ticked when the final archive is built and its scan log committed.
  The scan now decompresses the gzip results before searching (`99f2db8`). That turned up the word "desktop." in two RAGTruth
  answers, so the path pattern is now `desktop/` (`6d29813`). Dry run after 6d29813: 133 files, 16 gzip members, clean.
  Before the final build: the scan list itself named personal strings, so they moved to an uncommitted local file and the
  log numbers them (`78d9c12`). The first final build broke the anonymised pyproject.toml (the site pattern took a closing
  quote), fixed and now checked by the build (`f8a0362`). Final archive from `f8a0362`: 160 files, 24 gzip members, every
  pattern 0 files, clean, sha256 c7af0a8a5f01c50d39c27beef32a3558a2072a83bcddbd67c428f18489cffed4, in `dist/` (ignored), not
  uploaded. Scan log `paper/results/anon_scan.log`. `paper/reproduce.sh` run inside an extracted copy rebuilt every result
  file, figure and the draft byte-identical to the zip's own (`logs/study/anon-repro.log`, local).
  Rebuilt on 2026-12-27 from `5f1b0b3` after the renames: every scanned name and replacement now comes from local files,
  the old scan log is left out of the archive, 159 files, 13 patterns in 0 files, clean, sha256
  e6ba3b4561ce2c71a5b2665e8973e0932723d07b39afaec610a65c95483844ac, not uploaded.

## Done gate

- [x] G1. `docs/dev/study-report.md` on `waysV2`, compared line by line with the brief, hall-hunter on the report and the draft.
  hall-hunter on `paper/draft.md` and the report at `1b846db`, run by a separate agent given the files and the result files,
  not my conclusions: about 237 claims, 20 findings (3 major, 17 minor), no wrong number. Major: the report's speech count
  was the two-study total, the abstract generalised large-v3's invented-word result, and filler and mask were framed as
  robustness although in speech they cannot change the tests. Fixed in `bf20681`, along with the sign of the primary score,
  the mask's filled position, the absolute sanity correlations, the privacy line, branch history, reference status and
  the N4 dry run. One finding needs code: the prereg and the brief promise AP intervals and `tables.py` had none.
  AP intervals added from the same resamples (`078129a`), every other value unchanged. A second hall-hunter pass on what
  changed since `1b846db`: about 75 claims, no wrong number, six minor overstatements (GPU-run wording, Holm p of speech
  tests moving under filler and mask, number words, N4 wording, the merge commit's author, four references unread), all
  fixed, and the stale citation count in the N2 row.

## Log

Choices and their reasons, in order.

1. This file sits on `release/v1.0.0` during Phase A, so it reaches main with the merge of PR #14, next to `docs/dev/v1.0-report.md`. Phase A is the only work allowed on that branch, and the brief asks for the file on the first iteration.
2. Check logs stay out of the repository (they hold machine paths). They are kept in `logs/study/`, which git ignores, and each step here quotes the line that proves it.
3. The clock is frozen by a copy of the `time` module, handed to `ways.attribution` only, whose `time()` returns 0.0. Nothing else in the process sees it, so the mock server, torch and the CLI keep the real clock.
4. The README audit found `--prev-text-auto` described as showing what Whisper had read before a stretch. Its text matched the long-form run's in 4 of 8
   windows of the repo's own results, so the docs now call it an approximation. The code is unchanged.
5. The default (non-light) figure can still stop with a LayoutError on a crowded clip, as main does on its own black-box test clip. Changing that
   would change the original function's output, so it is a follow-up, like the 9 ms erasure bug.
6. This file leaves `release/v1.0.0` before the final checks, so main does not carry the study's notes. It comes back on `waysV2` with
   its history.
7. The draft release pointed at `release/v1.0.0`. With the branch gone GitHub refused to edit it, so it now targets the merge commit `d6c9171`, where
   the tag will be made on publish.
8. The dev split was paused for 47 minutes (15:23 to 16:10) to analyse two windows a tester sent. That analysis stays outside the
   repository because the cases contain non-commercial audio.
9. The pre-registered primary score for RQ1 is the audio's leave-one-out rise, WAYS 1.0.0's `d_audio`, because on dev it separated
   every class better than the Shapley audio share. The Shapley values are reported with every result, not tested.
10. The sanity checks run on dev only, as `paper/design.md` section 7 says. They check the method, not a hypothesis on held-out
    data, so they need no test split. Their pass rule was committed before they ran, so it was not set after seeing them.
11. The draft is rendered from `paper/draft.src.md`. Each number is a citation into a committed result file, and the renderer
    refuses a citation it cannot resolve and lists any digit typed outside one. Setup numbers come from `paper/results/facts.json`,
    which reads the constants from the study code itself, so the draft cannot drift from the code.
12. The tests of both questions form one Holm family (44 tests if every RQ1 pair is testable), not one per question. The brief asks for
    Holm across the pre-registered tests, and one family is the stricter reading. The RQ2 hypotheses and their code were committed
    before any RQ2 score existed, so the dev runs cannot have shaped them. `paper/design.md` had planned a likelihood-ratio test
    for the covariate gain. It was dropped for the held-out AUROC difference, because frozen dev-fitted models leave no nested fit to
    compare on the test split.
13. With large-v3 in the dev tables, its invented words are separated less well by −d_A (AUROC 0.894) than by surprisal (0.918)
    or entropy (0.928), while −d_A leads for its loops and copies. The RQ1 hypotheses stay as drafted. Changing them after
    seeing which model and class favour the score would be tuning the tests to the dev data.
14. HaluEval's right answers are mostly short names and its hallucinated answers longer sentences, so length alone nearly separates
    them (dev AUROC 0.981). The answer-level test on HaluEval was kept as written. It now asks for a gain over a strong length model,
    and the prereg says so. Changing it after seeing dev would have been the kind of tuning the freeze exists to stop.
15. Appendix A of the draft lists every pre-registered test, and each row's label is itself a citation of the test's id in
    `tests__test.json`, not typed. A typed label could drift from the numbers beside it if the family's order changed.
16. The compute statement counts the runs behind the reported results only (23.1 GPU hours in `compute.json`). Runs repeated to
    confirm a result overwrote their provenance and are not counted, and the draft says the project used more than that total.
