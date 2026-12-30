# AYL model study: progress

Brief of 2026-12-30: a whisper-small model trained with AADD's recipe, first on planted speech cues and then on
deception labels, explained with WAYS and checked with AADD, compared with an LLM reading the transcript. Every step
is checked only with evidence (a commit, a result file or a log).

- [x] R1. Deep research on speech behaviour during lying, and what voice, ASR and TTS work can detect. Five research
  notes in `research/notes/ayl-model/` and the synthesis in `research/notes/ayl-model-deep-research.md`
- [x] R2. Research finalised and the design pre-registered before any model is scored on deception labels:
  `research/ayl/model-prereg.md`
- [ ] 1. Cue model trained on planted cues with exact frame labels, validated on held-out speakers and test-clean
- [ ] 2. Lie model on the Real-life Trial set, folds grouped by case, with controls
- [ ] 3. WAYS erasure and AADD checks on the lie model
- [x] 4. LLM on the transcripts: voice alone, words alone and both (`experiments/results/ayl/lie_study.json`)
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
* 2026-12-30. R2 done: critical appraisal (eight threats with a countermeasure each), the load-bearing citations
  checked at the source (the split-by-speaker results and the speaker count on this set, the cross-dataset audio
  averages), and the pre-registration with one primary hypothesis, five secondary ones under Holm, the smallest effect
  of interest, power, controls sized to be seen, and what counts as a null. The README count confirms 32 named cases
  plus one unnamed clip, one case with 32 clips.
* 2026-12-30. Step 1 started: LibriSpeech train-clean-100 and dev-clean downloaded and checked against the published
  md5 sums. The 60,000-step cue-model run started from commit `0d286a8` on the GPU (about 525 steps a minute). At
  step 2,000 the dev-clean macro frame AUROC was 0.995. The test-clean score waits for the end of training.
* 2026-12-30. At the maintainer's request for longer and stronger training, a dated amendment to the
  pre-registration (`013f7ae`) was committed before any deception score: a whisper-large-v3 cue model trained for
  100,000 steps on cue sizes that reach the small sizes reported for real lies, a fine-tuned voice lie model with
  adapters, and a nested choice of the final model (H6) so its reported score never helped choose it. The code was
  checked on shuffled labels only (`3701e03`). `experiments/ayl/run_model_study.sh` now runs every GPU step in the
  pre-registered order behind the whisper-small run, which reached a dev-clean macro AUROC of 0.998 at step 26,000.
* 2026-12-30. The whisper-small cue model finished 60,000 steps in 114.5 minutes, best dev-clean macro frame AUROC
  0.9991 (`experiments/results/ayl-cues/train_log.json`). The run started from `0d286a8`. Its provenance records the
  commit at the end, `735e3c8`, because the commits in between only added options whose defaults leave the training
  windows byte-identical (checked) and documents. Weights stay in the ignored results folder.
* 2026-12-30. The pre-registered analysis ran once (`experiments/results/ayl/lie_study.json`). Failures first:
  * H2 failed. The voice lie model's AUROC is 0.454 (0.322 to 0.672), permutation p 0.755, and 0.458 to 0.501 over
    four more fold seeds. It did not beat the median-pitch baseline (difference -0.197) or the background-only model.
  * H1r failed. The filled-pause output correlates -0.106 with the transcript's fillers.
  * H3 failed (cue training against the raw encoder, -0.069) and H4 failed (zero-shot pitch-up, 0.548, p 0.18).
  * The pitch positive control reached 1.0, but pitch normalisation did not remove it (0.989), which fits the cue
    model reading the vocoder's trace rather than pitch. The hum control's manipulation check failed: AADD flagged
    hum on 12 percent of the controlled frames against 90 percent required, so that control is uninterpretable.
  * H1 passed on planted cues. H5 passed: the words model's AUROC is 0.645 (0.545 to 0.791), p 0.005, Holm 0.020,
    while it called 90 percent of clips deceptive. The fused model reached 0.555 (exploratory).
  * Exploratory: median pitch alone reached 0.651 (0.497 to 0.762), the size of the words result.
  * Section 6 erasure was not run, as pre-registered, because H2 failed. AADD's flagged share separates the labels at
    0.572 and the voice score's Spearman correlation with it is 0.02.
* 2026-12-30. The first cue-large run gave a NaN loss from the start. transformers loads whisper-large-v3 in its
  stored float16, so the optimiser stepped half-precision weights. The frame model is now cast to float32 after it
  is built, which changes nothing for whisper-small (stored in float32). A 300-step check then trained normally (loss
  0.47 to 0.068, dev macro AUROC 0.887 on the harder matched and wide cues) at about 70 steps a minute, so the
  100,000-step run takes about a day. The NaN run's outputs were deleted, and the queue restarts at cue-large.
