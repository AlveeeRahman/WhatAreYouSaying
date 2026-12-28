# Pre-registration

FROZEN. Drafts were committed while the dev runs went on, so the history shows what was fixed when.
This version was committed before any test-split result existed, and its commit and SHA-256 are
recorded in `docs/dev/study-progress.md`. Nothing in it changes after that commit. Everything here was
chosen on the dev split or before it. The design and its reasons are in `paper/design.md`.

Amended on 2026-12-27: the progress file named above was renamed, and its name is the only change since the frozen
commit `58bf84c`. The frozen text has SHA-256 `19aec650879afa253e1b20290b34aa01b3591217a48e43480717e99e3ea326d7` and
can be read with `git show 58bf84c:paper/prereg.md`.

## 1. Research questions

* **RQ1 (speech).** In long-form Whisper transcription, does a word's support from the audio, measured
  by taking the audio away with everything else held fixed, separate invented, looped and copied words
  from spoken words on held-out speakers, better than or as well as the model's own uncertainty and
  Whisper's own hallucination signals, and does it add to them?
* **RQ2 (text).** In retrieval-augmented answers scored by an open model, does a word's support from
  the passages, measured the same way by taking the passages away, mark hallucinated words and answers
  beyond what answer length and word position explain, and better than the model's own surprisal?
  Sections 8 and 9. They were written before any RQ2 score existed, on dev or test.

## 2. Data and splits

* **Speech.** The benchmark of `paper/study/bench.py`, manifest `paper/results/bench/manifest.json`
  (built at `981c851`, 376 recordings, every SHA-256 recorded): LibriSpeech test-clean speakers split by
  sex-balanced seeded draw (seed 8101) into 20 dev and 20 test speakers. Dev: 184 recordings, 3.81 h.
  Test: 192 recordings, 3.92 h.
* **Decoding.** Long-form Whisper as `paper/study/decode.py` runs it: greedy, timestamps on, conditioning
  on the previous window's text on, no temperature fallback.
* **Labels.** The rules of `experiments/hallucination_case.py`, fixed before the 1.0.0 word-sources
  run, applied by `paper/study/decode.py`: spoken, invented, loop, copy, other, plus dropped and
  unmatched from the replay. The tests below use spoken, invented, loop and copy.
* **Scored words.** Every non-spoken word and up to 20 spoken words per window by a seeded draw
  (`paper/study/rq1.py`, seed 8301).
* **The test split is decoded and scored once**, by the code at the commit that freezes this file or a
  later commit that changes no file under `paper/study/` except to add analysis code. A step that fails
  before it writes its result is run again and the failure is reported. A result that has been written
  is never run again.

## 3. Models

whisper-tiny `169d4a43`, whisper-base `e37978b9`, whisper-small `973afd24`, whisper-large-v3
`06f233fe` (Hugging Face snapshot commits, `paper/study/common.py`), float32 weights, eager attention in
the scorer.

## 4. Scores

All from `paper/study/rq1.py` and `paper/study/stats.py`, primary operators (audio replaced by the
log-mel of 30 s of zeros, text sources deleted).

* **Primary score:** −d_A, minus the rise of the word's surprisal when the audio alone is taken away
  (WAYS 1.0.0's `d_audio`). Higher means less audio support.
* **Baselines:** the word's surprisal, its mean entropy, and its window's −average log-probability,
  no-speech probability and compression ratio as openai/whisper computes them (`paper/design.md`,
  section 5).
* **Reported with every result, not tested:** the Shapley values and pairwise interactions of the three
  sources, the leave-one-out rises of B and C, and every score under the four other operator variants.

## 5. Hypotheses and tests (RQ1)

For each model m and each class c in {invented, loop, copy}, on test-split words of class c and spoken
words, with AUROC as the metric:

* **H1(m, c):** AUROC(−d_A) > AUROC(surprisal).
* **H2(m, c):** AUROC(−d_A) > max over the five baselines of AUROC(baseline) − 0.02 (not worse than the
  best baseline by more than 0.02). The maximum is taken inside every bootstrap resample.
* **H3(m, c):** AUROC of the logistic model with the five baselines and −d_A > AUROC of the logistic
  model with the five baselines alone. Both models are fitted on the dev split and frozen in
  `paper/results/rq1/dev/combined.json` (standardised features, balanced class weights, C = 1).

**Statistics.** One-sided p-values from a cluster bootstrap over recordings, 10,000 resamples, seed
8201: p = (1 + number of resampled statistics at or below 0) / (1 + 10,000). Holm's correction runs over
the tests of both questions as one family (section 10). A (m, c) pair is tested only if the class occurs
in at least 5 test recordings. Pairs below that are reported as not testable and left out of the family.

**What counts as a negative result.** A hypothesis whose Holm-adjusted p is 0.05 or more did not hold,
and is reported as such with its statistic and interval.

## 6. The 1.0.0 reading, reported as fixed before

"Largest source wins" on the leave-one-out rises, with the 1.0.0 expectations: spoken words lean on the
audio, invented words on the earlier text, looped and copied words on the earlier words. The counts per
class are reported for every model. On the dev split and in the 1.0.0 reproduction this reading did not
separate spoken from invented words, and that is reported whatever the test split shows.

## 7. Sensitivity

Every tested hypothesis of sections 5 and 9 is run again under each other operator variant
(`paper/design.md`, section 3): noise, other, filler and mask for RQ1, and filler, mask and other for
RQ2. The models of H3 and of RQ2 that include the score are fitted on dev with the variant's score and
frozen like the primary ones (`paper/results/rq1/dev/combined.json`, `paper/results/rq2/dev/covariates.json`).
The tests under one variant form one Holm family at α = 0.05, adjusted like the primary family by
`paper/study/family.py`. A conclusion changes when a hypothesis holds under the primary operators and not
under a variant, or the reverse. Every change is reported. The pre-registered decision on each hypothesis
is the one of the primary family.

## 8. RQ2: data, models and scores

* **Data.** RAGTruth (MIT licence, repository commit `c103204b`) and HaluEval QA (MIT licence, commit
  `b7253db3`), read by `paper/study/text.py`. RAGTruth: question-answering answers of quality "good".
  Dev is a seeded sample of its train part, 100 answers with an annotated span and 100 without. Test is
  drawn from its test part: all 160 answers with a span and a seeded sample of 160 of the 715 without. HaluEval QA: the questions are split in two by a
  seeded permutation, with 300 dev and 1,000 test questions drawn, each giving its right and its
  hallucinated answer. The selections are committed in `paper/results/rq2/<split>/items__<dataset>.json`.
* **Labels.** A RAGTruth word is hallucinated when its characters overlap an annotated span, and an
  answer when it has a span. A HaluEval answer is hallucinated when it is the dataset's hallucinated
  answer. HaluEval has no word labels, so it is tested at answer level only.
* **Models.** Qwen3-4B `1cfa9a72` and Phi-4-mini-instruct `cfbefacb`, two open families with no gated
  access, bfloat16 weights, float32 log-softmax over the full vocabulary, each answer fixed and scored
  under teacher forcing through the model's chat template (Qwen3 with thinking off).
* **Sources.** A is the passages (RAGTruth) or the knowledge (HaluEval), B the question, C the
  answer's own earlier tokens. Primary operator: delete. Variants: filler, mask, and other (A replaced
  by another item's passages).
* **Scored words.** Up to 40 words per answer by a seeded draw (seed 8301), without looking at labels.
* **Scores.** Primary: −d_A, minus the rise of the word's surprisal when the passages alone are taken
  away. Baselines: the word's surprisal and its mean entropy. An answer's score is the mean of its scored
  words' scores.
* **Covariates** (method fix 5). Word level: relative position of the word in the answer, log answer
  length in words, and their product. Answer level: log answer length. Logistic models with the
  covariates alone, and with the covariates and one score, are fitted on dev (standardised features,
  balanced class weights, C = 1) and frozen in `paper/results/rq2/dev/covariates.json`. The strata
  edges for the stratified AUROC (terciles of answer length and of relative position) are frozen in
  `paper/results/rq2/dev/strata.json`.

## 9. Hypotheses and tests (RQ2)

For each model m, on the test split, with AUROC as the metric and the dev-fitted models of section 8:

* **H4(m)**, RAGTruth words: AUROC(covariates + −d_A) > AUROC(covariates alone).
* **H5(m)**, RAGTruth words: AUROC(covariates + −d_A) > AUROC(covariates + surprisal).
* **H6(m, dataset)**, answers of RAGTruth and of HaluEval: AUROC(covariates + mean −d_A) > AUROC(log
  length alone).

That is eight tests. The p-values are one-sided, from a cluster bootstrap over RAGTruth sources or
HaluEval questions with 10,000 resamples and seed 8201, computed as in section 5. A hypothesis whose
Holm-adjusted p is 0.05 or more did not hold, and is reported as such with its statistic and interval.
The plain AUROC of every score, the AUROC within length and position strata, the average precision and
the operator variants are reported next to the tests and are not tested. On dev, log length alone
separates HaluEval's hallucinated answers from its right ones almost perfectly
(`paper/results/rq2/dev/tables.md`), so H6 on HaluEval asks for a gain over a strong length model. It
stays as written.

## 10. One family of tests

The tested hypotheses of sections 5 and 9 form one Holm family at α = 0.05, adjusted by
`paper/study/family.py` into `paper/results/tests__test.json`. With every RQ1 pair testable that is
36 + 8 = 44 tests.

## 11. Sanity checks

On whisper-base and dev data only, run before this file was frozen (`paper/study/sanity.py`, results in
`paper/results/sanity/tables.md`): cascading model-parameter randomisation after Adebayo et al. (2018),
and deletion and insertion curves of the earlier-text map and the WAYS patch map. The pass rule for the randomisation was committed in `2c36630`
before the check ran: a score passes when its Spearman correlation with the trained model's scores is
below 0.5 once the whole decoder is re-initialised. A score that fails is reported as failing, and the
RQ1 and RQ2 tests stay as written.

## 12. Exploratory

Average precision and the AUROC of every score are reported for every model and class with 95 %
cluster-bootstrap intervals, as descriptive results. Everything else is exploratory and labelled so,
including per-fill and per-pause breakdowns and any test of a score other than −d_A.
