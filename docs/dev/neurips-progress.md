# NeurIPS brief: progress

One line per step of the brief of 2026-12-25 (sections 2 to 6). A step is ticked only when its named
check passed. Each ticked line gives the commit and the evidence file.

## Phase A: close WAYS 1.0.0 (`release/v1.0.0`)

- [x] A1. Frozen clock in `tests/test_default_path.py`, `make test-default-path` on CPU and GPU, white box and black box. Check: 4 of 4 pass with every byte compared.
  Done at `b3db092`: `4 passed, 95 deselected in 633.46s`, every output file and stdout byte for byte, `seconds` included. Evidence: `logs/neurips/A1-test-default-path.log` (local, not committed).
- [x] A2. README, CLI reference and PyPI long description say fix 3 measures, never that it detects a hallucination. Humanizer on every changed public paragraph.
  Done at `b3db092`, no change needed: no public text says word sources detect or prove anything, and the README says the numbers describe what the model relied on, not whether a word was said. Evidence: `logs/neurips/A2-wording.txt` (local).
- [x] A3. Full check list at one head: lint, `make test`, `make test-gpu`, `make test-default-path`, both clean-environment runs, the lowest-versions run, the wheel check, the docs build.
  Done at `cea2a9a` (clean tree), 13:06 to 13:25: lint passed, `make test` 85 passed, `make test-gpu` 10 passed, `make test-default-path` 4 passed (every byte),
  clean environment CPU 85 passed (16 claimed, 61 loaded, 84 versions), cu128 95 passed (64 loaded, 103 versions), lowest versions 95 passed and 4 skipped
  (no git history and no CUDA there), wheel: twine strict passed, the wheel alone 85 passed, no AADD, docs: 24 pages, 44 links, 0 problems.
  Evidence: `logs/neurips/checks-A3/` (local). The run rewrote the two clean-environment logs (test time only) and the docs bundle, committed next.
- [x] A4. README in main's style: header and badges, Contents line, a section per new feature (paragraph, centred figure with caption, commands, Python), the word sources figure from a committed script, "What I verified" part on the reproduction, PyPI claim fixed and install from GitHub, word sources in Status. Flags checked against `ways --help` and `ways explain --help`, humanizer, hall-hunter, `sh docs-src/build.sh`. Check: 0 docs problems, nothing left from hall-hunter.
  Done at `374e7e9` and the commit after it. Figures by `experiments/readme_figures.py` (word sources from the result file, same bytes twice, light run with
  whisper-tiny pinned, provenance `code_dirty` false). Every README flag is in the CLI help (`logs/neurips/A4-flagcheck.txt`). Docs build 0 problems.
  hall-hunter on the README (an independent agent): 1 major, 6 minor, all fixed in `374e7e9` except two kept on purpose: Limitations ("three small
  English models and 260 short clips") stays as it is under the standing rule, and the CI badge and sentence stay because the header stays and
  they mean test CI. Found on the way: the light-mode guide's own `--light --figure` stopped with a LayoutError, fixed behind `--light` (`999fadd`).

- [ ] A5. Step A3 again at the final head, PR #14 body updated point by point, merged with `gh pr merge 14 --merge`. Check: main's head is the merge commit, `make test` passes in a fresh clone of main.
- [ ] A6. `release/v1.0.0` deleted once merged, wheel and sdist rebuilt from the merge commit and swapped into the draft release v1.0.0, merge commit and both sha256 values posted.

## Phase B setup (`research/neurips`)

- [ ] B1. `research/neurips` from main after the merge, `research/ayl` merged into it with a merge commit, every ayl file checked, `research/ayl` deleted.
- [ ] B2. Study code under `paper/` and `experiments/`, anything in `ways` behind an opt-in, frozen-clock default-path test still passes.

## Method fixes

- [ ] M1. Exact Shapley values over the three sources (8 coalitions per word) with pairwise interactions, next to the raw per-source changes.
- [ ] M2. Position sensitivity: delete, same-length neutral filler, attention mask. Report whether any conclusion changes.
- [ ] M3. Audio baseline: silence, noise at a matched level, audio from another utterance.
- [ ] M4. Generated benchmark from CC BY LibriSpeech with synthetic noise, long pauses and bursts across fixed seeds, words labelled by alignment, dev and test split by speaker, test scored once.
- [ ] M5. ayl length confound: length-matched results and a logistic model with length and position as covariates.
- [ ] M6. ayl source (c), the same three-source design as speech.

## Study, pre-registered

- [ ] S1. `paper/prereg.md` written, hall-hunter run, committed, commit and file hash recorded before any test-split run.
- [ ] S2. RQ1 speech on the held-out split: whisper-tiny, base, small, large-v3 at pinned revisions, baselines (surprisal, entropy, average log-probability, no-speech probability, compression ratio), AUROC and AP per class with cluster-bootstrap 95% intervals over clips.
- [ ] S3. RQ2 text: three-source design on RAG answers, RAGTruth only if its licence allows, one more dataset, two open model families, no gated access.
- [ ] S4. Deletion and insertion curves, model-randomisation sanity check (Adebayo et al. 2018, read first).
- [ ] S5. Holm correction across the pre-registered tests, every result reported, exploratory work labelled.
- [ ] S6. `paper/reproduce.sh` regenerates every table and figure from committed raw results, provenance on every result file, total GPU hours recorded.

## NeurIPS readiness

- [ ] N1. `paper/checklist.md`: every item of the latest NeurIPS checklist answered with a pointer to its evidence.
- [ ] N2. `paper/draft.md` with a claims ledger covering every number.
- [ ] N3. Every reference checked at its primary source and marked read in full or in part.
- [ ] N4. `paper/make_anon_zip.sh`, the zip scanned for names, URLs, accounts and sites, scan log committed, nothing uploaded.

## Done gate

- [ ] G1. `docs/dev/neurips-report.md` on `research/neurips`, compared line by line with the brief, hall-hunter on the report and the draft.

## Log

Choices and their reasons, in order.

1. This file sits on `release/v1.0.0` during Phase A, so it reaches main with the merge of PR #14, next to `docs/dev/v1.0-report.md`. Phase A is the only work allowed on that branch, and the brief asks for the file on the first iteration.
2. Check logs stay out of the repository (they hold machine paths). They are kept in `logs/neurips/`, which git ignores, and each step here quotes the line that proves it.
3. The clock is frozen by a copy of the `time` module, handed to `ways.attribution` only, whose `time()` returns 0.0. Nothing else in the process sees it, so the mock server, torch and the CLI keep the real clock.
4. The README audit found `--prev-text-auto` described as showing what Whisper had read before a stretch. Its text matched the long-form run's in 4 of 8
   windows of the repo's own results, so the docs now call it an approximation. The code is unchanged.
5. The default (non-light) figure can still stop with a LayoutError on a crowded clip, as main does on its own black-box test clip. Changing that
   would change the original function's output, so it is a follow-up, like the 9 ms erasure bug.
6. This file leaves `release/v1.0.0` before the final checks, so main does not carry the study's notes. It comes back on `research/neurips` with
   its history.
