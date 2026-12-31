# AYL as a WAYS feature set: progress

Brief of 2026-12-30: AYL becomes part of the WAYS toolchain in this repository, easy to use, with feature groups named
"What Are You Saying features" and "Are You Lying features". Text-to-speech scenarios where a speaker switches from
truth to scripted lies feed the AYL model. A critical comparison with every voice lie, stress and credibility product
decides where AYL is better and where it is not. Every step is checked only with evidence.

- [x] M1. Market research: every voice or speech lie, stress, risk or credibility product, service, repo and system.
  `research/notes/ayl-market.md` and six notes in `research/notes/ayl-market/`
- [ ] M2. Critical review of AYL against the market and the science, with a researched fix for each flaw
- [x] M3. Dropped on 2026-12-30 at the maintainer's request, after the research showed that a synthetic voice
  does not lie, so scripted truth-then-lie audio could only test planted changes, not teach lying. The research is kept in
  the market review
- [ ] M4. AYL inside the WAYS toolchain: one install line, quick start, Python API, grouped docs
- [ ] M5. Sourced comparison table, with where AYL is not better
- [ ] M6. The running model study finished, reported and fact-checked

## Log
* 2026-12-30. M3 dropped by the maintainer's decision. Nothing was rendered or trained. The running GPU queue
  (whisper-large-v3 cue model, then the nested lie models) continues unchanged.
* 2026-12-30. M4 in progress: `ways ayl ...` (`ef49b8d`), docs grouped into What Are You Saying features and Are You
  Lying features (`51ad992`).
* 2026-12-30. M1 done. Six research tracks and one synthesis. No product or open project was found with an
  independent test against known ground truth showing it detects lies from voice. No open voice concealed-information
  test was found. California Penal Code section 637.3 requires the speaker's prior written consent for voice-based
  truth analysis, and the EPPA leaves private employers no exemption for voice tools. Both feed M2 and M4.
