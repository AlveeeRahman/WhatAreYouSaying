# AYL model study: progress

Brief of 2026-12-30: a whisper-small model trained with AADD's recipe, first on planted speech cues and then on
deception labels, explained with WAYS and checked with AADD, compared with an LLM reading the transcript. Every step
is checked only with evidence (a commit, a result file or a log).

- [x] R1. Deep research on speech behaviour during lying, and what voice, ASR and TTS work can detect. Five research
  notes in `research/notes/ayl-model/` and the synthesis in `research/notes/ayl-model-deep-research.md`
- [ ] R2. Research finalised and the design pre-registered before any model is scored on deception labels
- [ ] 1. Cue model trained on planted cues with exact frame labels, validated on held-out speakers and test-clean
- [ ] 2. Lie model on the Real-life Trial set, folds grouped by case, with controls
- [ ] 3. WAYS erasure and AADD checks on the lie model
- [ ] 4. LLM on the transcripts: voice alone, words alone and both
- [ ] 5. More data: what DOLOS and the Columbia CSC set need from the maintainer
- [ ] 6. Test on data the model never saw
- [ ] 7. Report with every number traced, and a fact-check

## Log

* 2026-12-30. R1 done: five research tracks (behaviour and brain, acoustics of deception corpora, speech models and
  LLMs, datasets and access, planted cues and transfer) and one synthesis with 16 design rules, each marked as an
  inference. The cue generator and training script were written beside it (`6bebf37`). They touch no deception label.
  A 300-step check on test-clean speakers trained and resumed correctly. The round-trip sham edits replaced zero-strength
  edits, which left the audio unchanged (61 dB signal to difference). A unit test caught inserted pauses filled with
  quiet speech, now fixed.
