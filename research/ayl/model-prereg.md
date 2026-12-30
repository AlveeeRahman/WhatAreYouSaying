# Pre-registration: a Whisper cue model, and whether what it learns says anything about lies

Committed on 2026-12-30, before any model in this study is trained or scored on a deception label. The cue
generator and its training script (`experiments/ayl/cues.py`, `experiments/ayl/train_cues.py`) were written and
checked on LibriSpeech before this commit. They never touch a deception label. Nothing below changes after this
commit. Any change gets a dated note in the last section, and a result produced under a changed plan is labelled
exploratory.

The evidence behind every choice is in `research/notes/ayl-model-deep-research.md` and the five notes in
`research/notes/ayl-model/`. The earlier audit of the same court set is in `research/ayl/audit-prereg.md` and
`docs/dev/ayl-report.md`.

## 1. Critical appraisal of the plan before it is fixed

Strengths. The cue model can be tested against exact labels, which no real deception corpus offers. The court
set is small, but every test keeps a case whole. Earlier work on this set reported 75 percent accuracy with a split
that leaks speakers. Under a split by speaker the same features fall to an AUC of 0.741 with visual features, 0.448
for prosody alone and 0.490 for rate, pause and confidence features (Sharma et al. 2026, arXiv 2606.22699, Tables 2
and 4, read in full on 2026-12-30).

Critical threats, with the countermeasure for each:

1. Construct validity. Planted pauses, pitch rises and fillers are what listeners believe lying sounds like.
   Measured effects in real lies are small and inconsistent: pitch d = 0.21, latency 0.02, pauses near 0 (DePaulo
   et al. 2003, verified in `research/notes/verified-citations.md`), and filled pauses point in opposite directions
   in two instructed-lie corpora (`research/notes/ayl-model/acoustic-cues-corpora.md`). Countermeasure: the cue
   claim and the lie claim are tested and reported separately, and the cue model is never described as a lie
   detector.
2. Label quality and source confounds. Court labels come from verdicts. Truthful exoneree clips come from other
   sources than the trial footage. Countermeasure: a channel-only baseline, a background-only baseline, AADD's
   degradation flags, and a positive control that plants a channel shortcut strong enough to be seen.
3. Leakage through people. The 121 clips come from 32 cases named in the README plus one clip with no entry. One
   case holds 32 clips, 22 of them deceptive. 25 of the 32 named cases have one label only (counted from the local
   README on 2026-12-30, names hashed and never printed). Countermeasure: every fold keeps a case whole, every
   interval resamples cases, and the case is the unit of the permutation test.
4. Shortcuts through speaker and sex. A sex-only classifier is reported to match published results on this set
   (Mambreyan et al. 2022, not read in full), and dropping gender and age features cut the best split-by-speaker
   result from 0.741 to 0.678 (Sharma et al. 2026). No face, speaker or demographic model is run on these people.
   Countermeasure: a median-pitch-only baseline stands in for sex and speaker, and the voice model must beat it.
5. Artefacts of the editing. Cue detectors can learn the editing instead of the cue (Negroni et al. 2024, read in
   `research/notes/ayl-model/synthetic-cues-transfer.md`). Countermeasure: round-trip sham edits that carry the
   editing without the cue, splices only inside silences, filtered test copies, and checks on real speech.
6. Small sample and low power. With 121 clips the earlier audit's intervals were 0.24 AUROC wide, which implies a
   standard error near 0.061. Under that error the study has about 80 percent power to put the lower bound of a
   one-sided 95 percent interval above 0.5 when the true AUROC is 0.65, and about 50 percent when it is 0.60. It is
   not powered to show that one model beats another by a few points. This is stated up front and limits what a
   null can mean.
7. Multiplicity and researcher freedom. Many models, heads and baselines are possible. Countermeasure: one primary
   hypothesis, a fixed secondary family with Holm correction, fixed settings with no tuning on any test fold, and
   everything else labelled exploratory.
8. Cross-dataset claims. Audio-only models average 50.8 to 52.9 percent accuracy when moved between deception
   datasets (Guo et al., arXiv 2405.06995, Table III, read on 2026-12-30). Only one deception set with audio is
   usable here without signed agreements. Countermeasure: the only test on unseen data that this study can run is
   the cue model applied without any deception training (H4). A true cross-dataset test waits on more data
   (section 8).

## 2. Data

* Cue training: LibriSpeech train-clean-100 (251 speakers). Checkpoint choice: dev-clean (40 other speakers).
  Cue test: test-clean (40 other speakers), scored once after training. CC BY 4.0, archives checked against the
  published md5 sums.
* Deception: the Real-life Trial set (Perez-Rosas et al. 2015), 121 clips, 61 deceptive and 60 truthful, in an
  ignored local cache. Never redistributed. Case names are hashed when read. Audio is taken from each clip at 16 kHz
  mono. Transcripts are used as given, fillers kept.
* No recording of a live user enters this study. Recordings the maintainer may make of their own voice are a
  separate, exploratory within-person study (section 7) and stay outside the repository.

## 3. Models, fixed before any deception score

Cue model. AADD's `WhisperFrameModel` with the whisper-small encoder, 8 s windows, AADD's weighted sum over all
encoder layers and its convolutional head, six sigmoid outputs per 20 ms frame: pause, filled pause, pitch up,
slower, faster and louder. AADD's masked binary cross-entropy. AdamW, learning rate 3e-5 for the encoder and 1e-3
for the head, 1,000 warm-up steps, cosine decay, batch 12, 60,000 steps (720,000 windows, about 1,600 hours of
planted audio), seed 9001, checked on dev-clean every 2,000 steps. AADD's own degradations (noise,
crowd, reverberation, codecs, filters, hum, clipping and packet loss) are added to 60 percent of windows, with their
labels not trained. Cue strengths: pauses of 0.3 to 1.5 s, fillers of 0.25 to 0.7 s built from a steady vowel of the
same speaker, pitch up 1 to 4 semitones, rate 0.75 to 0.92 and 1.10 to 1.35, louder by 3 to 9 dB. Sham edits: a
splice that inserts nothing, a pitch shift up and back down, a stretch and its inverse. The checkpoint with the
best dev-clean macro frame AUROC is kept.

Voice lie model (primary). Each clip is cut into 8 s windows with 1 s overlap. The trained cue model's encoder, frozen,
gives hidden states for every layer. These are combined with the cue model's own learned layer weights, then
pooled over frames (mean and standard deviation, 1,536 numbers per window) and averaged over a clip's windows.
An L2 logistic regression (C = 1.0, balanced class weights, features standardised inside each training fold)
gives the clip score. Nothing is tuned.

Comparison models under the same folds:

* Raw-encoder model: the same pipeline on the original whisper-small encoder (AADD's initial equal layer weights),
  to test whether cue training adds anything (H3).
* Cue-output model: per clip, the mean probability and the share of speech frames above 0.5 for each of the six
  cues (12 numbers), same logistic regression. This is the interpretable voice model.
* Words model: Qwen3-8B (snapshot `b968826d`), run locally, zero-shot, one fixed prompt on the transcript
  (appendix A), with the probability of the deceptive label read from the next-token probabilities of the two label
  words. No reasoning is generated. No example from the test case is ever in the prompt, because there are no
  examples.
* Fused model: the mean of the voice and words scores after each is turned into a percentile rank against its own
  training-fold scores. Nothing is fitted.
* References from the earlier audit, same 33 groups: voice features 0.573, words TF-IDF 0.643, channel 0.378.

Shortcut baselines, same folds and regression:

* Median pitch only (one number per clip, in semitones), standing in for sex and speaker.
* Channel only: the earlier audit's four channel measures from non-speech stretches.
* Length only: clip duration and transcript word count.
* Background only: the primary pipeline on the clip with every speech region replaced by low-level noise at the
  clip's own floor, so only the recording channel and background remain.

## 4. Hypotheses and outcomes

Folds: five folds grouped by case, stratified by label (scikit-learn `StratifiedGroupKFold`, shuffle on), repeated
with fold seed 11 for every reported number. Out-of-fold scores are pooled over the five folds. Intervals: 2,000
bootstrap resamples of cases (seed 505), percentile method. Paired comparisons resample the same cases for both
models. Four more fold seeds (12 to 15) are run for the primary model only and reported as a stability check.

Primary hypothesis.

* H2. The voice lie model separates deceptive from truthful clips: the AUROC is above 0.5. Test: the lower bound
  of the one-sided 95 percent bootstrap interval lies above 0.5, confirmed by a permutation test (1,000 shuffles of
  the clip labels, each followed by the full fold-wise refit, seed 606, p < 0.05). Smallest effect of interest: AUROC 0.60. To count as a voice effect beyond speaker and channel, the
  paired difference against the median-pitch baseline and against the background-only baseline must also have
  lower bounds above 0. If H2 passes but either paired test fails, the result is reported as "separates the labels,
  not shown to go beyond speaker or channel".

Secondary hypotheses, Holm-corrected as one family of five at alpha 0.05:

* H1. The cue model detects planted cues on unseen speakers. On test-clean, every cue's frame AUROC is at least 0.90,
  and for each edited cue the AUROC of planted frames against sham-edited frames is at least 0.85. Reported with
  intervals from resampling test windows, and per strength bin (section 5).
* H1r. The filled-pause output tracks real fillers. Across the 121 court clips, the Spearman correlation between the
  model's count of filled-pause events (runs of at least 5 frames above 0.5) and the count of "um", "uh", "ah" and
  "er" in the transcript is above 0. Smallest effect of interest: 0.30. This uses no deception label.
* H3. Cue training helps. The paired difference in AUROC between the voice lie model and the raw-encoder model is
  above 0.
* H4. The cue model alone, never trained on a deception label, separates the labels. The pre-specified score is the
  clip mean of the pitch-up probability over speech frames, higher meaning deceptive, the direction of the
  meta-analytic pitch effect (DePaulo et al. 2003, d = 0.21). AUROC above 0.5 by the H2 test, with no training at
  all, so no folds.
* H5. The words model separates the labels: AUROC above 0.5 by the H2 test.

Exploratory, reported with intervals and no claim: the fused model, the cue-output model, each shortcut baseline on
its own, H4 with the other five cue scores in both directions, per-strength cue curves, calibration and balanced
accuracy at a threshold of 0.5 fixed now, the rate at which the words model calls "deceptive", and the layer weights
the cue model learned.

## 5. Controls

Cue model:

* Sham control (part of H1), as above.
* Filtered copies: test-clean windows high-passed at 4 kHz and, separately, low-passed at 60 Hz. A cue the model
  still detects in the 60 Hz copy, where speech is gone, is an artefact detector. Reported for every cue.
* Strength curves: test windows with one cue at fixed strengths (pitch 0.5, 1, 2 and 4 semitones, rate 0.95, 0.9 and
  0.8, louder 1.5, 3 and 6 dB, pauses 0.15, 0.3 and 0.6 s). Sizes below the training range show how the model
  behaves at the small sizes reported for real lies.
* Real speech without edits: pitch-up frames against frames whose pYIN pitch is at least 2 semitones above the
  window median, on unedited test-clean windows (frame AUROC, exploratory). The pause output against measured
  silences is part of the training target and is not counted as a separate result.

Lie models:

* Negative control: the H2 permutation distribution, with its mean and 95th percentile reported.
* Positive control, voice. A copy of the set in which every deceptive clip gets a 2-semitone pitch rise over its
  whole length. The voice lie model must reach an AUROC of at least 0.90 on this copy, and erasing the planted
  cue must remove the gain. Manipulation check before scoring: median measured pitch of deceptive clips rises by
  1.5 to 2.5 semitones.
* Positive control, channel. A copy in which every deceptive clip gets a 50 Hz hum 15 dB below its speech level.
  Manipulation check before scoring: AADD's hum probability is at or above 0.5 on at least 90 percent of frames of
  the controlled clips. Then the channel baseline must reach at least 0.90, and AADD's per-clip hum share must
  separate the labels with at least 0.90. This replaces the earlier audit's hum at 30 dB below speech, which
  raised the noise floor by only 0.6 dB and failed.
* If a positive control fails, the matching null result is reported as uninterpretable, not as evidence of
  absence.

## 6. Explanations (WAYS and AADD)

Run only for a model whose H2 test passes, and otherwise reported as not run.

* WAYS erasure on the voice lie model. Each clip is cut into 1 s segments. Each segment in turn is replaced by the
  clip's own background, and the change in the clip's out-of-fold score is recorded. Reported: the share of the
  score change carried by segments where the cue model flags each cue, against the share of time those segments
  take (a ratio of 1 means no preference), with case-bootstrap intervals.
* AADD. For each clip, the share of frames AADD flags as degraded, and the noise-focus ratio of the erasure map
  against AADD's flags, as defined in WAYS. A voice score that tracks AADD's flags (Spearman above 0.3 with an
  interval above 0) is reported as channel-driven.
* A pitch-erasure cost is read as speaker or sex until a version with pitch normalised per case shows the same
  cost.

## 7. Optional within-person recordings

If the maintainer records their own voice, the design follows the instructed-lie format: the same 24 questions,
with lies on a random half chosen by a seeded script, plus a block where the answers are true but the maintainer
is told they will be suspected. Recordings stay outside the repository and are never redistributed. Results are
within-person only, exploratory and reported separately from everything above. The AYL card test remains the
supported way to use the tool, and it saves nothing.

## 8. What would make the cross-dataset test possible

DOLOS and T4-Deception need a faculty supervisor and a signed release agreement. The CSC corpus needs an
organisation-signed LDC licence and a fee that could not be confirmed. RODeCAR needs an individual user agreement.
None of this can be done from this machine. When a second set is available, the plan is fixed now: train the voice
lie model on one set, score it on the other with no change, and report the AUROC with case or speaker-grouped
intervals. A result near 0.5 is the expected outcome given the 51 to 53 percent audio-only averages above, and is
published as such.

## 9. What counts as a null, and stopping rules

* H2 fails: "the voice lie model did not separate verdict labels in this set beyond chance at the smallest effect
  of interest this study can detect". Because power at 0.60 is about 50 percent, a failed H2 is not evidence that
  the voice carries no signal, and the report says so.
* Every pre-registered analysis runs once on its fixed settings. A bug fix is the only reason to rerun. It gets a
  dated note and all affected results are rebuilt.
* The cue model is trained once for the fixed number of steps. If it diverges or crashes, it resumes from its last
  checkpoint. A change to its settings after a deception score exists makes every later lie result exploratory.
* Every result file gets a provenance record from `ways.provenance`, and every number in the report is read from
  a result file.

## Appendix A. The words prompt

System: "You will read a transcript of a person speaking in a courtroom or a recorded statement. Decide whether the
statement is truthful or deceptive. Answer with one word, Truthful or Deceptive."

User: "Transcript: <transcript as given, fillers kept>. Answer:"

The score is p(Deceptive) / (p(Truthful) + p(Deceptive)) over the first answer token, with thinking turned off in
the chat template.

## Departures

### Amendment of 2026-12-30, made before any model was scored on a deception label

The maintainer asked for longer, stronger training and a final voice-only model. Everything below is added before
any deception score exists, so it is confirmatory where marked. Nothing in sections 1 to 9 is removed.

1. A second cue model, cue-large: the whisper-large-v3 encoder in the same AADD frame model, trained with the recipe
   of section 3 for 100,000 steps with batch 12, learning rate 2e-5 for the encoder, and gradient checkpointing if
   memory needs it. It trains on a wider range of cue sizes that reaches the small sizes reported for real lies:
   pitch up 0.5 to 4 semitones, rate 0.85 to 0.95 and 1.05 to 1.30, louder 1.5 to 9 dB, pauses 0.15 to 1.5 s.
   It is scored on test-clean by the same script and the same H1 rule. The whisper-small cue model of section 3
   stays the model of H1 and H2.
2. A fine-tuned voice lie model. The cue model's encoder, frozen, with low-rank adapters (rank 8, on the query and
   value projections of every encoder layer), the cue model's layer weighting made trainable, attentive statistics
   pooling and one output. Training windows are random 8 s crops of training clips, drawn so that every case is
   equally likely (then a clip of that case, then a crop), with AADD's degradations on half of the windows. AdamW,
   learning rate 2e-4, weight decay 0.05, 1,500 steps of batch 16, cosine decay, bf16. Three seeds per fold,
   averaged. A clip's score is the mean over its 8 s windows with 1 s overlap. Nothing is tuned on a test fold.
3. The final model, chosen without looking at the test folds. Four candidates: frozen whisper-small with logistic
   regression (the H2 model), frozen whisper-large with logistic regression, the fine-tuned model on whisper-small,
   and the fine-tuned model on whisper-large. Inside each outer training set, four inner folds grouped by case
   (seed 21) score each candidate, and the candidate with the best inner AUROC is trained on the whole outer
   training set and scores the outer test fold. The outer folds are those of section 4.
   * H6 (added to the secondary family, which becomes six under Holm): the AUROC of this nested selection procedure
     is above 0.5, by the H2 test without the permutation step, which would mean refitting every candidate 1,000
     times. The candidate chosen in each outer fold is reported.
   * This number, not the best of the four on the test folds, is the one reported as the final model's
     performance. The four candidates' plain out-of-fold AUROCs are reported as exploratory.
4. The final model sent to the maintainer is the H6 procedure's choice refitted on all 121 clips. Its expected
   performance on new people is the H6 interval, and no other number is quoted for it.

### Departure of 2026-12-30, before cue-large was trained and before any deception score

The section 5 check on real speech found that the whisper-small cue model's pitch-up output barely tracks natural
pitch rises of 2 semitones or more in unedited test-clean speech (frame AUROC 0.534, interval 0.519 to 0.549), while it
finds planted rises of 0.5 semitones almost perfectly (0.999). The likely reason is that a planted rise passed through
the vocoder once while the round-trip sham passed twice, so the editing trace differed. cue-large therefore trains with
matched processing (`--matched` in `experiments/ayl/train_cues.py`): the whole window passes the vocoder twice for every
pitch or rate edit, with a net change only inside the cue region and none for a sham. Everything else in item 1 of
the amendment holds. The whisper-small result stands as measured and is reported with this check.
