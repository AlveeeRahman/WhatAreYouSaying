# Study design: where a word's support comes from, in speech and in text

Working design for the study on `research/neurips`, written 2026-12-25 before any study code ran. It
fixes the six method problems found in the 1.0.0 report (section 4 of the brief) and says how each is
measured. `paper/prereg.md` freezes the parts that touch the held-out split, after the dev split has
been used to size the benchmark and check the code. Everything here may change on the dev split. Nothing
may change after the pre-registration commit.

## 1. Questions

* **RQ1, speech.** In long-form Whisper transcription, do the three-source scores of a word (audio,
  earlier text, the window's own earlier words) separate spoken words from invented, looped and copied
  ones on a held-out split, better than the model's own uncertainty and Whisper's own hallucination
  signals?
* **RQ2, text (`ayl`).** Does the same three-source design, with the retrieved passages in place of the
  audio, separate hallucinated from supported tokens and answers of RAG answers, once answer length and
  token position are accounted for?

## 2. The three sources and the game over them

For a word w scored under teacher forcing, S_w(T) is its surprisal in nats (the sum over its tokens of
the full-vocabulary negative log-probability) when only the sources in T are present.

| source | speech (Whisper, one long-form window as decoded) | text (RAG answer) |
|---|---|---|
| A | the window's audio (its log-mel input) | the retrieved passages |
| B | the earlier-text block after `<|startofprev|>` | the question or task instruction |
| C | the window's transcript tokens before w | the answer's tokens before w |

The value of a coalition is the surprisal it removes against the empty coalition,
v(T) = S_w(∅) − S_w(T), so v(∅) = 0. Three numbers come from the 8 coalitions of every word.

* **Raw leave-one-out**, as in WAYS 1.0.0: d_i = S_w(N∖{i}) − S_w(N), the rise when source i alone is
  taken away. This is what 1.0.0's `--word-sources` reports.
* **Exact Shapley values** (method fix 1): φ_i = Σ_{T ⊆ N∖{i}} |T|!(2−|T|)!/3! · [v(T∪{i}) − v(T)].
  They sum to v(N) = S_w(∅) − S_w(N), so the three sources share one total and no source wins by being the
  only one whose removal also removes the others' help.
* **Pairwise Shapley interaction indices** (Murofushi and Soneda 1993, axiomatised by Grabisch and Roubens 1999): I_ij = ½ [Δ_ij(∅) + Δ_ij({k})], with
  Δ_ij(T) = v(T∪{i,j}) − v(T∪{i}) − v(T∪{j}) + v(T), k the third source. A large I_AC says that the audio
  and the earlier words help a word only together.

A source that does not exist for a word is a null player: B for a window without earlier text, C for
the first word of a window. Its Shapley value is 0 by construction and the other two split the total.
Analyses that read B use only words whose window has earlier text.

**Why the 1.0.0 leave-one-out favours C.** Removing C deletes the whole left context, so the word loses
the sentence before it and, in timestamp mode, the timestamps that place it in the audio. Spoken words rose by a median of 11.02 nats without C in
the reproduction, more than without the audio (4.76), and "largest source wins" put 93 % of spoken words
on C. The Shapley value charges C only for what it adds over every coalition of the other two, and the
interaction index makes the "only together" part visible instead of hiding it in d_C.

## 3. How a source is taken away (method fixes 2 and 3)

Every coalition is scored with the same function (`score_sequences` of the WAYS backend for speech, the
same teacher-forced pass for text), so all 8 values of a word are comparable.

**Text sources (B and C), three operators.** Whisper's decoder and the text models have learned or
rotary positions, so deleting tokens moves the later ones.

| operator | what replaces the removed tokens | positions of the tokens after them |
|---|---|---|
| delete (primary, as 1.0.0) | nothing | shift left |
| filler | the same number of one neutral token: Whisper's token for a single space, the text models' token for a single space | kept |
| mask | the tokens stay, and the attention mask hides them from every later position | kept |

**Audio (A), three operators.** Long stretches without speech are linked to Whisper's hallucinations
(Koenecke et al., FAccT 2024), so digital silence is not a neutral reference.

| operator | what replaces the window's audio |
|---|---|
| silence (primary, as 1.0.0) | digital zeros, the log-mel of 30 s of zeros |
| noise | pink noise at the RMS of the window's own audio, from a seed per window |
| other | the same length of another recording of the same split, by another speaker, chosen by a seed per window |

**Text source A (passages).** delete (primary), filler, and "other": another item's passages of the
same split, which the ayl pilot ran as "replaced".

The primary operators are the 1.0.0 ones, so the study measures what WAYS ships. The sensitivity
analysis changes one operator at a time and recomputes every pre-registered result. A conclusion
"changes" when a pre-registered test changes its verdict after Holm correction, or a reported AUROC
moves by more than its own 95 % interval half-width.

## 4. The speech benchmark (method fix 4)

**Speech.** LibriSpeech test-clean (CC BY 4.0, already in the repo's sources): 40 speakers, 20 F and
20 M in `SPEAKERS.TXT`, 87 chapters.

**Split by speaker.** A seeded draw puts 10 F and 10 M speakers in dev and the other 20 in test. No
speaker, chapter or utterance is in both.

**Recordings.** Each speaker's chapters are cut into blocks of consecutive utterances of about 45 s of
speech. Each block becomes one recording: the utterances joined by 0.6 s of room tone, with one pause
inserted after the middle utterance. The pause has one of three lengths (10, 20, 30 s) and one of four
fills (digital silence, room tone, louder pink noise, room tone with 3 to 5 noise bursts), assigned in
a balanced design from a seed, so every split has every pause and fill in nearly equal numbers. All
noise comes from seeded generators (`ways.testclip`), so the build is the same bytes every time, and a
manifest records each recording's parts, its reference text and the SHA-256 of every input and output.

**Decoding.** Long-form Whisper as in the 1.0.0 reproduction: greedy, timestamps on, conditioning on
the previous window's text on, no temperature fallback. The replay records each window's encoder input
and full decoder sequence, so every score is computed on what Whisper saw.

**Word labels**, by alignment of the hypothesis to the reference with the WAYS text normaliser, under
the rules fixed before the 1.0.0 word-sources run (`experiments/hallucination_case.py`):

* spoken: not an insertion against the reference (substitutions count as spoken, since they are
  aligned to a word that was said),
* copied: an inserted word inside a word 4-gram that the reference also holds,
* invented: inserted, in a run of at least 4 words with at least 4 different words, at least half of
  them different, and no reference 4-gram,
* looped: inserted, in a run of at least 4 words with fewer than half of them different,
* other: any other inserted word,
* dropped: written in a window and cut by the long-form logic before it became a segment.

**Size.** The dev split is decoded first by all four models. Its yields of invented, looped and copied
words fix the scoring budget written into the pre-registration, before the test split is decoded.

**Scoring budget.** Every non-spoken word of every window is scored. Spoken words are sampled, up to a
fixed number per window by a seeded draw, so that clean windows and the spoken words next to a
hallucination are both represented. The number is fixed on the dev split.

## 5. Baselines

Per word, from the same reference pass:

* **surprisal** S_w(N),
* **entropy**: the mean over the word's tokens of the full-vocabulary entropy at the scoring position.

Per window, Whisper's own signals, computed as openai/whisper computes them (commit `86098128` of
`openai/whisper`, `whisper/decoding.py` and `whisper/utils.py`, read on 2026-12-25), each word taking its
window's value:

* **average log-probability**: the sum of the decoded tokens' log-probabilities divided by the number of
  tokens plus one (`avg_logprob = sum_logprobs / (len(tokens) + 1)`),
* **no-speech probability**: the probability of the no-speech token at the start-of-transcript position
  of the first decoding step (`probs_at_sot[:, tokenizer.no_speech]`),
* **compression ratio** of the window's text: bytes of the UTF-8 text over bytes of its zlib compression.

openai/whisper takes the log-probabilities after its logit filters (suppressed tokens, timestamp rules).
The study takes them from the same teacher-forced full-vocabulary pass as every other score and says so.

## 6. Text (RQ2, method fixes 5 and 6)

**Data.** RAGTruth (MIT, word-level hallucination spans, the ayl pilot's set) and HaluEval QA (paired
supported and hallucinated answers to the same question with its knowledge passage). The licence of
each is read from its repository's licence file before any download and written into the results. A
dataset that needs a sign-in or accepted terms is skipped and named.

**Models.** Two open families with no gated access, cached here at pinned revisions: Qwen3-4B (Qwen,
`1cfa9a72`) and Phi-4-mini-instruct (Microsoft, `cfbefacb`). The Hub's `gated` flag is checked and
recorded before use.

**Source C** (fix 6) is the answer's own earlier tokens, taken away with the same three operators as
speech, so both studies run one method.

**Length and position** (fix 5). Word-level results are reported within strata of relative word
position and answer length, and answer-level results within strata of answer length, with the strata
fixed on dev. A logistic model with log length, relative position and their interaction as covariates
is fitted on dev with and without each source score, and the gain is reported as the AUROC difference
on the held-out split with a cluster-bootstrap interval. A likelihood-ratio test was planned here and
dropped before any RQ2 score existed: the models are fitted on dev and frozen, so on the test split
there is no nested fit for it to compare, and the held-out AUROC difference is the comparison a reader
can check.

**Splits.** RAGTruth's own train and test split: dev is a seeded sample of its train part, test is its
test part. HaluEval QA: a seeded split by question.

## 7. Faithfulness and sanity checks

* **Deletion and insertion curves** on the two maps that rank more than three elements: the earlier-text
  token map (`prev_text_map`) and the WAYS patch map of the audio. Elements are removed (or restored)
  in the order of their score and in a seeded random order, the word's surprisal is tracked, and the
  area between the two curves is reported.
* **Model randomisation** (Adebayo et al., NeurIPS 2018): the decoder's layers are re-initialised from
  the top down, one more at each step, and the three-source scores and the earlier-text map are
  recomputed. A score that keeps its rank correlation with the trained model's under randomisation
  reflects the input, not the model. Adebayo et al. set no numeric threshold, so the pre-registration
  fixes one. The paper was read in full (`paper/refs/adebayo-protocol.md`).

## 8. Statistics

AUROC (Mann-Whitney) and average precision per class against spoken words, and per model. 95 %
intervals from a cluster bootstrap over recordings (speech) or items (text), 2,000 resamples, seed
recorded. Comparisons between scores are paired on the same resamples. The pre-registered tests are
one-sided, corrected by Holm across all of them. Every pre-registered result is reported, including
those that fail. Anything else is labelled exploratory.

## 9. What runs where

Study code lives in `paper/study/` and `experiments/`. The `ways` package is not changed. If a
measurement needs the package, it goes behind an option that is off by default, and the frozen-clock
default-path test is run again. Every result file gets a provenance record (code commit, `code_dirty`,
model revisions, seeds, versions, GPU, wall time). `paper/reproduce.sh` rebuilds every table and figure
from the committed results.
