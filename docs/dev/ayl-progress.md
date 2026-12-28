# AYL build: progress

One line per step of the AYL build brief of 2026-12-27, with its commit and evidence. Design: `research/ayl/voice-design.md`.

- [x] 1. Package skeleton: `ayl` package and command, optional extra, no change to the default output of `ways`.
  `aa2dca4`: make test 88 passed, default-path 4 of 4 with the GPU visible (local logs).
- [x] 2. Measurement layer, validated on synthetic audio with known ground truth.
  `5394d11`, `d686ed4`: `experiments/results/ayl/measures__test.json`.
- [x] 3. Spoken concealed-information protocol and within-person scoring, no verdict.
  `2cc2020`: `experiments/results/ayl/scoring.json`, `tests/ayl/test_cit.py`.
- [x] 4. Explanation layer with WAYS-style erasure and voice edits, with positive controls.
  `852ef3f`: `experiments/results/ayl/explain.json`.
- [x] 5. Stage 0 card-test runner, in memory only, validated end to end on synthetic speech.
  `9a9d062`: `experiments/results/ayl/runner.json`, `tests/ayl/test_live.py`. The live run is the user's.
- [x] 6. Audit of the open trial dataset, pre-registered before scoring.
  `7850e11` prereg before scoring, `852ef3f` results: `experiments/results/ayl/audit.json`. Both positive controls failed.
- [x] 7. Research checks where a step needs more evidence, every cited number verified.
  `2fdbcb6`, `6c5c074`, `24c6937`: `research/notes/verified-citations.md`.
- [x] 8. Docs, plain English, with the research-tool and US law note, hall-hunter on docs and report.
  `77cc20c`: `docs-src/ayl.md`, docs build 0 problems over 25 pages, fact-check in the report.
- [x] 9. Report `docs/dev/ayl-report.md`, compared line by line with the brief.
  `docs/dev/ayl-report.md`.
