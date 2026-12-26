# Where does a word come from? Three-source attribution of hallucinated words in speech recognition and retrieval-augmented generation

Draft. Every number written in digits is a citation in `paper/draft.src.md` that `paper/study/render.py` fills in
from a committed result file, and `paper/claims_ledger.md` lists each one. Counts written as words were checked
against the same files. A related-work section and a conclusion
are not written yet.

## Abstract

A speech recogniser or a retrieval-augmented model sometimes writes words its input does not support. We
ask where each word comes from. Three sources can support a word: the input (the audio, or the retrieved
passages), the prompt (the earlier text, or the question) and the model's own earlier words. For every
word we take each source away, score the fixed output again under teacher forcing, and report the
leave-one-out rise in surprisal, exact Shapley values over the three sources and their pairwise
interactions, under several ways of taking a source away. We test the measure on a benchmark of read
speech with inserted pauses and noise, split by speaker, with every word labelled against the known
reference, and on RAGTruth and HaluEval, under a pre-registration committed before the test split was
decoded. The audio's leave-one-out support separated looped and copied words from spoken words in all four
Whisper models and beat token surprisal, with AUROCs of {{rq1/test/tables.json:models.whisper-large-v3.classes.loop.scores.neg_d_A.auroc|.3f}} and
{{rq1/test/tables.json:models.whisper-large-v3.classes.copy.scores.neg_d_A.auroc|.3f}} for whisper-large-v3. For invented words in whisper-large-v3 it fell below surprisal
({{rq1/test/tables.json:models.whisper-large-v3.classes.invented.scores.neg_d_A.auroc|.3f}} against {{rq1/test/tables.json:models.whisper-large-v3.classes.invented.scores.surprisal.auroc|.3f}}), though it
still added to a model of the five baselines. In whisper-tiny it was above surprisal, but with invented words in only
{{rq1/test/tables.json:models.whisper-tiny.classes.invented.n_recordings_with|d}} recordings none of its tests held after correction, and the other two models invented words in too
few recordings to test. Taking the source with the largest leave-one-out rise as the source of
a word did not separate the classes. On RAGTruth the passage support added to answer length and word
position, though entropy, in an exploratory comparison, added as much. Of the {{tests__test.json:n_tested|d}} pre-registered tests that the data allowed,
{{tests__test.json:n_holds|d}} held after Holm correction.

## 1 Introduction

Whisper and other sequence-to-sequence recognisers sometimes write words that nobody said, and long
stretches without speech are linked to it [1]. A reader of the transcript cannot tell such a word from a
spoken one by looking at it. The decoder writes each word from three things: the audio of the current
window, the text of the earlier windows it reads as a prompt, and the words it has just written. A
spoken word should need the audio. An invented word, a loop or a copy may lean on the text instead. We
ask, for every word, how much each of the three supports it, by taking sources away under teacher
forcing and measuring how much less likely the word becomes. The same question applies to
retrieval-augmented generation, where a word of an answer may come from the retrieved passages, the
question or the answer so far.

Erasing part of the input and watching the output change is a common way to ask what a neural model
used [14], and it carries two traps. Removing a source is not neutral, because what replaces it is itself
an input the model reacts to, and silence is linked to the words Whisper invents [1]. Credit also depends on how
sources are combined, because a source that carries the others tends to win a leave-one-out comparison.
We address the first by fixing one removal operator per source and repeating every result under the
others, and the second by reporting exact Shapley values and pairwise interactions next to the raw
rises.

Our contributions are these.

1. A three-source erasure game over the audio or the passages, the earlier text and the earlier words,
   with exact Shapley values, pairwise interactions and three or four removal operators per source. Its
   leave-one-out audio support is the measure our released tool reports.
2. A generated benchmark of long-form recordings built from LibriSpeech with long pauses of silence,
   room tone, noise or bursts, in which every word of a Whisper transcript is labelled spoken, invented,
   looped, copied or other by alignment to the known reference.
3. A pre-registered test on held-out speakers against Whisper's own hallucination signals for four
   model sizes, and the same design on two question-answering datasets with answer length and word
   position controlled, with every pre-registered result reported, including the ones that fail.

## 2 Method

### 2.1 Three sources of a word

An autoregressive model writes each word from what it is given and what it has already written. For a
long-form speech recogniser the word has three sources: the audio of the current window (A), the text of
the earlier windows that the decoder reads as a prompt (B), and the window's own transcript before the
word (C). For a retrieval-augmented language model the same three are the retrieved passages (A), the
question or task (B) and the answer before the word (C).

We score a word $w$ under teacher forcing. $S_w(T)$ is its surprisal in nats, the sum over its tokens
of the full-vocabulary negative log-probability, when only the sources in $T \subseteq N = \{A, B, C\}$
are present. The value of a coalition is the surprisal it removes,

$$
v(T) = S_w(\emptyset) - S_w(T), \qquad v(\emptyset) = 0 .
$$

All eight coalitions of a word are scored by the same code on the same teacher-forced tokens, so their
values are comparable.

### 2.2 Leave-one-out, Shapley values and interactions

The leave-one-out rise of source $i$ is $d_i = S_w(N \setminus \{i\}) - S_w(N)$. Leave-one-out favours
whichever source carries the others: taking away C removes the whole left context, and with it the
sentence and the timestamps that tie the word to the audio. We therefore also report the exact Shapley
value of each source [4],

$$
\phi_i = \sum_{T \subseteq N \setminus \{i\}} \frac{|T|!\,(|N| - |T| - 1)!}{|N|!} \bigl[v(T \cup \{i\}) - v(T)\bigr],
$$

which shares $v(N)$ among the three sources, and the pairwise Shapley interaction index in the form given
by Grabisch, Marichal and Roubens [13], who trace it to [8] and its axioms to [3],

$$
I_{ij} = \tfrac{1}{2}\bigl[\Delta_{ij}(\emptyset) + \Delta_{ij}(\{k\})\bigr], \qquad
\Delta_{ij}(T) = v(T \cup \{i, j\}) - v(T \cup \{i\}) - v(T \cup \{j\}) + v(T),
$$

with $k$ the third source. A large $I_{AC}$ means the audio and the earlier words support the word only
together. A source that a word does not have (no earlier text, or the first word of a window) is a null
player with value zero.

### 2.3 Taking a source away

Removal is part of the definition of an erasure attribution, so we fix one operator per source as
primary and vary each in a sensitivity analysis.

* Text sources. The primary operator deletes the tokens. Because the decoder has learned positions,
  deletion shifts every later position, so we also replace the tokens with the same number of a neutral
  filler token (a single space), keeping positions, and hide them with the attention mask, keeping both
  positions and tokens. The one exception is the position that predicts the word's first token: it would
  read its own token, so under the mask that token becomes the filler.
* Audio. The primary operator replaces the window with digital silence. Long stretches without speech are
  associated with Whisper hallucinations [1], so silence is not a neutral reference. We also replace the
  window with pink noise at the level of its own speech, and with audio of another speaker from the same
  split, both from fixed seeds.

### 2.4 Scores for a word

The primary score is $-d_A$, minus the rise in surprisal when the audio alone is taken away, which is the
measurement our released tool reports. A high value, a small rise, means the word does not need the audio. We report
$-\phi_A$, $\phi_B$, $\phi_C$ and $-I_{AC}$ next to it.

## 3 Setup

### 3.1 A speech benchmark with known references

We build recordings from LibriSpeech test-clean [7], released under CC BY 4.0. A seeded draw (seed
{{facts.json:constants.common.SEEDS.split|d}}) puts {{facts.json:bench.dev.female|d}} female and
{{facts.json:bench.dev.male|d}} male speakers in the development split and the other
{{facts.json:bench.test.speakers|d}} speakers in the test split. The two splits share
{{facts.json:bench.speaker_overlap|d}} speakers. Each speaker's chapters are cut into
blocks of consecutive utterances of about {{facts.json:constants.bench.BLOCK_S|.0f}} s of speech, and
each block becomes one recording with one long pause after its middle utterance. The pause lasts
{{facts.json:constants.bench.PAUSES.0|.0f}}, {{facts.json:constants.bench.PAUSES.1|.0f}} or
{{facts.json:constants.bench.PAUSES.2|.0f}} s and holds digital silence, room tone, louder pink noise or
room tone with noise bursts, dealt in a balanced design from a seed. The development split has
{{facts.json:bench.dev.recordings|d}} recordings ({{facts.json:bench.dev.audio_hours|.2f}} h of audio,
{{facts.json:bench.dev.speech_hours|.2f}} h of speech) and the test split
{{facts.json:bench.test.recordings|d}} ({{facts.json:bench.test.audio_hours|.2f}} h,
{{facts.json:bench.test.speech_hours|.2f}} h). Every input and output is recorded by its SHA-256, and
the build gives the same bytes on every run.

### 3.2 Decoding and word labels

Each recording is transcribed by whisper-tiny, base, small and large-v3 [6] at pinned revisions, with
long-form greedy decoding, timestamps, conditioning on the previous window's text and no temperature
fallback. We replay the decoder to keep each window's encoder input and full token sequence, so every
score is computed on what the model saw. Hypothesis words are aligned to the reference after text
normalisation and labelled spoken (aligned to a reference word), copied (an inserted word inside a word
four-gram the reference also holds), invented (an inserted run of at least four words, at least four of
them and at least half of them distinct, with no reference four-gram), looped (an inserted run of at least
four words in which fewer than half are distinct) or other.
The rules were fixed before any result of this study was seen. Every non-spoken word is scored, with up
to {{facts.json:constants.rq1.K_SPOKEN|d}} spoken words per window drawn with a fixed seed.

### 3.3 Baselines

Per word we report the surprisal $S_w(N)$ and the mean full-vocabulary entropy over its tokens. Per window
we compute Whisper's own hallucination signals as the reference implementation does: the average
log-probability (the sum of the decoded tokens' log-probabilities over the number of tokens plus one), the
probability of the no-speech token at the start of the transcript, and the compression ratio of the
window's text [6]. Each word takes its window's value.

### 3.4 Text

The second study applies the same game to retrieval-augmented answers. Source A is the retrieved
passages, B is the question and C is the answer's own earlier tokens. The answer is fixed and scored under
teacher forcing by an open model through its chat template, so the scoring model reads an answer that
another system wrote. RAGTruth [9] marks the spans of an answer that its passages do not support, in
answers written by {{facts.json:text.test.ragtruth.generators|d}} language models. From its
question-answering answers we draw {{facts.json:text.dev.ragtruth.hallucinated|d}} answers with a span and
as many without from its training part for development, and all
{{facts.json:text.test.ragtruth.hallucinated|d}} test answers with a span and as many without for testing.
A word is hallucinated when it overlaps a span. HaluEval QA [10] pairs a supported and a hallucinated
answer to the same question and knowledge passage. Its questions are split in two by a seeded
permutation, and we draw {{facts.json:text.dev.halueval.groups|d}} development and
{{facts.json:text.test.halueval.groups|d}} test questions. HaluEval has no word labels, so it is used at
answer level only. Both datasets are released under the MIT licence.

The scoring models are Qwen3-4B [11] and Phi-4-mini-instruct [12], from two open families with no gated
access, at pinned revisions. Up to {{facts.json:constants.text.K_WORDS|d}} words per answer are scored,
drawn with a fixed seed without looking at the labels. The operators are those of the speech study, with
another item's passages in place of another speaker's audio. An answer's score is the mean over its
scored words. A long answer has more room for an unsupported span, so every score is also reported within
{{facts.json:constants.tables_rq2.N_STRATA|d}} strata of answer length (and of relative word position for
words), and through logistic models with log length, relative position and their product as
covariates. The strata edges and the models are fitted on development data and frozen.

### 3.5 Statistics

We report the AUROC and average precision of each score for each class against spoken words, with
{{facts.json:constants.stats.interval_level|.0%}} intervals from a bootstrap that resamples recordings,
so words of one recording stay together. The pre-registered tests and their Holm correction [5] are in
`paper/prereg.md`, committed before the test split was decoded. A class enters the tests for a model only
when at least {{facts.json:constants.tables.tests_min_recordings|d}} test recordings hold it. Results
outside the pre-registration are marked exploratory.

Every GPU run behind the reported results used one {{compute.json:steps.0.gpu|}} GPU and wrote its wall time to its
provenance record. The
runs behind the reported results took {{compute.json:gpu_hours|.1f}} GPU hours, summed in
`paper/results/compute.json`. Runs repeated only to confirm a result and development runs whose outputs
were replaced are not in that total, so the project as a whole used more.

## 4 Results

### 4.1 Speech

On the test split, whisper-large-v3 produced {{rq1/test/tables.json:models.whisper-large-v3.classes.invented.n_positive|d}} invented words in
{{rq1/test/tables.json:models.whisper-large-v3.classes.invented.n_recordings_with|d}} recordings, {{rq1/test/tables.json:models.whisper-large-v3.classes.loop.n_positive|d}} looped words in
{{rq1/test/tables.json:models.whisper-large-v3.classes.loop.n_recordings_with|d}} and {{rq1/test/tables.json:models.whisper-large-v3.classes.copy.n_positive|d}} copied words in {{rq1/test/tables.json:models.whisper-large-v3.classes.copy.n_recordings_with|d}}, against
{{rq1/test/tables.json:models.whisper-large-v3.classes.invented.n_spoken|d}} sampled spoken words. The smaller models invented less. whisper-base invented words in
{{rq1/test/tables.json:models.whisper-base.classes.invented.n_recordings_with|d}} test recordings and whisper-small in {{rq1/test/tables.json:models.whisper-small.classes.invented.n_recordings_with|d}}, too few for the
pre-registered tests, so those two cells were not tested. The AUROC and average precision of every score for
every model and class, with {{facts.json:constants.stats.interval_level|.0%}} intervals, are in `paper/results/rq1/test/tables.md` and drawn in
`paper/figures/rq1_auroc__test.svg`. Appendix A lists every pre-registered test with its Holm-adjusted
p-value. Of the {{tests__test.json:n_tested|d}} tests that could be run across both studies, {{tests__test.json:n_holds|d}} held at
{{tests__test.json:alpha|.2f}}.

Looped and copied words lean on the audio less than spoken words do, and the audio support shows it.
For whisper-large-v3, $-d_A$ reached an AUROC of {{rq1/test/tables.json:models.whisper-large-v3.classes.loop.scores.neg_d_A.auroc|.3f}} ({{rq1/test/tables.json:models.whisper-large-v3.classes.loop.scores.neg_d_A.auroc_ci.0|.3f}} to {{rq1/test/tables.json:models.whisper-large-v3.classes.loop.scores.neg_d_A.auroc_ci.1|.3f}}) for loops and
{{rq1/test/tables.json:models.whisper-large-v3.classes.copy.scores.neg_d_A.auroc|.3f}} ({{rq1/test/tables.json:models.whisper-large-v3.classes.copy.scores.neg_d_A.auroc_ci.0|.3f}} to {{rq1/test/tables.json:models.whisper-large-v3.classes.copy.scores.neg_d_A.auroc_ci.1|.3f}}) for copies, where surprisal reached {{rq1/test/tables.json:models.whisper-large-v3.classes.loop.scores.surprisal.auroc|.3f}} and
{{rq1/test/tables.json:models.whisper-large-v3.classes.copy.scores.surprisal.auroc|.3f}}. H1, the audio support above surprisal, held for both classes in all four models,
for example {{tests__test.json:tests.30.statistic|+.3f}}, interval {{tests__test.json:tests.30.ci.0|+.3f}} to {{tests__test.json:tests.30.ci.1|+.3f}} for loops and {{tests__test.json:tests.33.statistic|+.3f}}, interval {{tests__test.json:tests.33.ci.0|+.3f}} to {{tests__test.json:tests.33.ci.1|+.3f}} for copies in whisper-large-v3.
Whisper's compression ratio is the hard baseline here, because a loop repeats text and a copy repeats a
phrase. It reached {{rq1/test/tables.json:models.whisper-large-v3.classes.loop.scores.compression_ratio.auroc|.3f}} for loops and {{rq1/test/tables.json:models.whisper-large-v3.classes.copy.scores.compression_ratio.auroc|.3f}} for copies in whisper-large-v3.
H2 asks that the audio support be no worse than the best of the five baselines by more than
{{rq1/test/tests.json:margin|.2f}} AUROC. It held for loops in all four models, and for copies only in whisper-small. For
copies in the other three models the interval of the difference included zero, as in whisper-large-v3 ({{tests__test.json:tests.34.statistic|+.3f}}, interval {{tests__test.json:tests.34.ci.0|+.3f}} to {{tests__test.json:tests.34.ci.1|+.3f}}).
H3 asks whether the audio support adds to a logistic model of the five baselines
fitted on development data. It held for loops in whisper-base and whisper-large-v3 and for copies in
whisper-tiny, base and small. The gains were small: {{tests__test.json:tests.32.statistic|+.3f}}, interval {{tests__test.json:tests.32.ci.0|+.3f}} to {{tests__test.json:tests.32.ci.1|+.3f}} for loops in whisper-large-v3. Where H3
failed, the difference was positive but its Holm-adjusted p-value was above {{tests__test.json:alpha|.2f}}.

Invented words are the case the method was built for, and here the audio support did not beat the model's
own uncertainty. For whisper-large-v3 it reached {{rq1/test/tables.json:models.whisper-large-v3.classes.invented.scores.neg_d_A.auroc|.3f}} ({{rq1/test/tables.json:models.whisper-large-v3.classes.invented.scores.neg_d_A.auroc_ci.0|.3f}} to {{rq1/test/tables.json:models.whisper-large-v3.classes.invented.scores.neg_d_A.auroc_ci.1|.3f}}), below surprisal at
{{rq1/test/tables.json:models.whisper-large-v3.classes.invented.scores.surprisal.auroc|.3f}} and entropy at {{rq1/test/tables.json:models.whisper-large-v3.classes.invented.scores.entropy.auroc|.3f}}. H1 and H2 failed, with differences of
{{tests__test.json:tests.27.statistic|+.3f}} and {{tests__test.json:tests.28.statistic|+.3f}}. H3 held: added to the five baselines, the audio support raised the
AUROC by {{tests__test.json:tests.29.statistic|+.3f}}, interval {{tests__test.json:tests.29.ci.0|+.3f}} to {{tests__test.json:tests.29.ci.1|+.3f}}. So the audio support carries information about invented words that the baselines
lack, but on its own it ranks them less well than surprisal does. whisper-tiny invented {{rq1/test/tables.json:models.whisper-tiny.classes.invented.n_positive|d}} words in
{{rq1/test/tables.json:models.whisper-tiny.classes.invented.n_recordings_with|d}} recordings. There the audio support reached {{rq1/test/tables.json:models.whisper-tiny.classes.invented.scores.neg_d_A.auroc|.3f}} against {{rq1/test/tables.json:models.whisper-tiny.classes.invented.scores.surprisal.auroc|.3f}} for
surprisal, but with so few recordings none of its three tests held after Holm (H1 {{tests__test.json:tests.0.statistic|+.3f}}, interval {{tests__test.json:tests.0.ci.0|+.3f}} to {{tests__test.json:tests.0.ci.1|+.3f}},
Holm-adjusted p {{tests__test.json:tests.0.p_holm|.3f}}).

The pre-registered reading of the pilot, that the source with the largest leave-one-out rise is the one a
word came from, does not separate the classes. For whisper-large-v3 the earlier words had the largest rise
for {{rq1/test/tables.json:models.whisper-large-v3.lean.spoken.C|d}} of the {{rq1/test/tables.json:models.whisper-large-v3.classes.invented.n_spoken|d}} spoken words and for {{rq1/test/tables.json:models.whisper-large-v3.lean.invented.C|d}} of the {{rq1/test/tables.json:models.whisper-large-v3.classes.invented.n_positive|d}} invented
words. The Shapley values in `paper/figures/rq1_shapley__test.svg` show why. Earlier words carry most of
the surprisal of most words in every class. The audio's share is smaller, and it is what differs between
the classes: spoken words keep some of it, along with a large interaction between audio and earlier words,
while invented, looped and copied words keep little of either. The audio's Shapley value separates the classes less well than its leave-one-out rise, with an AUROC
of {{rq1/test/tables.json:models.whisper-large-v3.classes.invented.scores.neg_phi_A.auroc|.3f}} for invented words in whisper-large-v3 against {{rq1/test/tables.json:models.whisper-large-v3.classes.invented.scores.neg_d_A.auroc|.3f}}.

How a source is taken away changes few conclusions (`paper/figures/rq1_operators__test.svg`). The filler
and the mask change only how text is taken away. In speech they leave the audio support and the baselines
as they are, so the speech statistics, intervals and raw p-values cannot change under them. Their
Holm-adjusted p-values still move with the text tests in the same family, and no speech conclusion changed.
Only the scores that take text away move. For
invented words in whisper-large-v3, the AUROC of the audio's Shapley value was {{rq1/test/tables.json:models.whisper-large-v3.sensitivity.invented.filler.neg_phi_A|.3f}} with the filler,
against {{rq1/test/tables.json:models.whisper-large-v3.sensitivity.invented.primary.neg_phi_A|.3f}} with deletion. In the text study, where they do act on the passages, the same tests held under
each, {{tests__test.json:sensitivity.filler.n_holds|d}} and {{tests__test.json:sensitivity.mask.n_holds|d}} of the {{tests__test.json:sensitivity.filler.n_tested|d}} in the whole family. For the audio itself, noise at a
matched level in place of silence changed one conclusion: whisper-tiny's H3 for invented words held. Audio
from another utterance changed four, each from holding to not holding: H2 for loops in whisper-base and
whisper-small, H2 for copies in whisper-small, and H3 for loops in whisper-large-v3.

### 4.2 Text

On its own, the passage support $-d_A$ separated hallucinated from supported RAGTruth words only weakly,
with an AUROC of {{rq2/test/tables.json:results.ragtruth/Qwen3-4B.word.scores.neg_d_A.auroc|.3f}} for Qwen3-4B and {{rq2/test/tables.json:results.ragtruth/Phi-4-mini-instruct.word.scores.neg_d_A.auroc|.3f}} for Phi-4-mini. The
pre-registered question is whether it adds to answer length and word position. In every tested
comparison the difference was positive and its interval lay above zero. Added to the covariates it raised the word-level AUROC from {{rq2/test/tests.json:tests.0.auroc_reference|.3f}} to {{rq2/test/tests.json:tests.0.auroc|.3f}} for
Qwen3-4B (difference {{rq2/test/tests.json:tests.0.statistic|+.3f}}, {{facts.json:constants.stats.interval_level|.0%}} interval {{rq2/test/tests.json:tests.0.ci.0|+.3f}} to {{rq2/test/tests.json:tests.0.ci.1|+.3f}}) and to {{rq2/test/tests.json:tests.12.auroc|.3f}} for
Phi-4-mini ({{rq2/test/tests.json:tests.12.statistic|+.3f}}, {{rq2/test/tests.json:tests.12.ci.0|+.3f}} to {{rq2/test/tests.json:tests.12.ci.1|+.3f}}). With the same covariates it also beat surprisal, by
{{rq2/test/tests.json:tests.1.statistic|+.3f}} ({{rq2/test/tests.json:tests.1.ci.0|+.3f}} to {{rq2/test/tests.json:tests.1.ci.1|+.3f}}) and {{rq2/test/tests.json:tests.13.statistic|+.3f}} ({{rq2/test/tests.json:tests.13.ci.0|+.3f}} to {{rq2/test/tests.json:tests.13.ci.1|+.3f}}). At answer level, the mean support over an
answer's scored words added {{rq2/test/tests.json:tests.8.statistic|+.3f}} ({{rq2/test/tests.json:tests.8.ci.0|+.3f}} to {{rq2/test/tests.json:tests.8.ci.1|+.3f}}) and {{rq2/test/tests.json:tests.20.statistic|+.3f}} ({{rq2/test/tests.json:tests.20.ci.0|+.3f}} to {{rq2/test/tests.json:tests.20.ci.1|+.3f}}) to log length
on RAGTruth. On HaluEval, where log length alone already reached {{rq2/test/tests.json:tests.24.auroc_reference|.3f}}, it added
{{rq2/test/tests.json:tests.24.statistic|+.3f}} ({{rq2/test/tests.json:tests.24.ci.0|+.3f}} to {{rq2/test/tests.json:tests.24.ci.1|+.3f}}) and {{rq2/test/tests.json:tests.28.statistic|+.3f}} ({{rq2/test/tests.json:tests.28.ci.0|+.3f}} to {{rq2/test/tests.json:tests.28.ci.1|+.3f}}). Every one of these differences stayed
positive under the filler, mask and other operators (the variant rows of `rq2/test/tests.json`).
After Holm across both studies, seven of the eight text tests held. The answer-level test on RAGTruth
for Qwen3-4B did not: its raw p-value was {{tests__test.json:tests.38.p|.4f}} and its adjusted one {{tests__test.json:tests.38.p_holm|.3f}}.

The gain over length and, at word level, surprisal is not a gain over every signal the model offers. Entropy, which the
pre-registration did not compare, did as well with the same covariates: its word-level AUROC was
{{rq2/test/tables.json:results.ragtruth/Qwen3-4B.word.scores.cov+entropy.auroc|.3f}} for Qwen3-4B and {{rq2/test/tables.json:results.ragtruth/Phi-4-mini-instruct.word.scores.cov+entropy.auroc|.3f}} for Phi-4-mini, against
{{rq2/test/tables.json:results.ragtruth/Qwen3-4B.word.scores.cov+neg_d_A.auroc|.3f}} and {{rq2/test/tables.json:results.ragtruth/Phi-4-mini-instruct.word.scores.cov+neg_d_A.auroc|.3f}} for the passage support. At answer level on
RAGTruth, mean entropy reached {{rq2/test/tables.json:results.ragtruth/Qwen3-4B.answer.scores.cov+mean_entropy.auroc|.3f}} for Qwen3-4B against
{{rq2/test/tables.json:results.ragtruth/Qwen3-4B.answer.scores.cov+mean_neg_d_A.auroc|.3f}} for the passage support. This comparison is exploratory.

### 4.3 Sanity checks

On whisper-base and development data, we re-initialised the model's weights from the top of the decoder
down to the encoder's input, after Adebayo et al. [2], and scored the same {{sanity/tables.json:randomise.n_words|d}}
words in {{sanity/tables.json:randomise.n_windows|d}} windows after each step. A score passes when its Spearman
correlation with the trained model's scores falls below {{sanity/tables.json:randomise.rho_pass|.1f}} once the whole
decoder is random, a threshold committed before the check ran. Every score passed. The largest signed
correlation at that point was {{sanity/tables.json:randomise.after_decoder.rho_d_A|.3f}}, for the audio's leave-one-out rise. The rule tests the signed
scores. Their sizes kept more of their order for the earlier text, with Spearman correlations of the absolute
values of {{sanity/randomise.json:curve.6.rho_abs_d_B|.3f}} for $d_B$ and {{sanity/randomise.json:curve.6.rho_abs_phi_B|.3f}} for $\phi_B$. A window that opens a recording has no earlier text, so
its words score zero on $B$ under both models, which makes the sizes agree for those words.

Deletion and insertion curves [15] ask whether a map ranks first the inputs the model relies on. For the
earlier-text map, deleting the top-ranked tokens raised a word's surprisal by
{{sanity/tables.json:textmap.deletion.area|.3f}} nats more than deleting the same fraction in a random order, averaged over
the fractions ({{facts.json:constants.stats.interval_level|.0%}} interval {{sanity/tables.json:textmap.deletion.area_ci.0|.3f}} to {{sanity/tables.json:textmap.deletion.area_ci.1|.3f}},
{{sanity/tables.json:textmap.n|d}} words from {{sanity/tables.json:textmap.n_groups|d}} recordings). For the audio patch map of our
released tool, erasing the top-ranked patches raised it by {{sanity/tables.json:audiomap.deletion.area|.3f}} nats more than
random patches ({{sanity/tables.json:audiomap.deletion.area_ci.0|.3f}} to {{sanity/tables.json:audiomap.deletion.area_ci.1|.3f}},
{{sanity/tables.json:audiomap.n|d}} tokens of {{sanity/tables.json:audiomap.n_groups|d}} utterances). Keeping only the top-ranked part
left the surprisal lower than keeping a random part of the same size, with insertion areas of
{{sanity/tables.json:textmap.insertion.area|.3f}} and {{sanity/tables.json:audiomap.insertion.area|.3f}} nats, both with intervals below zero.

## 5 Limitations

The speech benchmark is read audiobook speech with pauses and noise inserted, so its hallucinations are
the ones such gaps provoke. Spontaneous speech, accents and real recording conditions may give other
kinds, and a score that separates the classes here need not separate them there. The classes come from
alignment rules, not from human judgement, so a word the rules call invented may be a fair guess at speech
the reference lacks. How a source is taken away is a choice of the method, not a property of the model,
and every number depends on it. We therefore report every operator variant next to the primary one. In
the text study the answers were written by other systems and scored by two open models, so a score
measures what the scoring model needs from the passages, not what the writing model used. The intervals
resample recordings, RAGTruth sources and HaluEval questions. Each hallucination class in speech is held
by a subset of the recordings, so the number of those recordings, not the number of words, sets how
precise its estimate is. On the test split whisper-base and whisper-small invented words in too few recordings for
the pre-registered tests, so what we report for invented words rests on whisper-tiny and whisper-large-v3.
In the text study entropy matched the passage support once length and position were controlled, so the
gain we report is over length and position, and over surprisal at word level, not over every signal the
model offers.

## 6 Broader impact

A per-word measure of what a model relied on can help a person who checks a transcript or a generated
answer decide where to look first, in settings such as clinical dictation where an invented sentence is
costly. The measure does not say whether a word is true. A word with little audio support can still be
right, and a word the audio supports can still be wrong. The score should direct a human check and never
stand in for one, and reading low support as proof of a hallucination, or high support as proof of
accuracy, would misuse it. The study uses public read speech and public question-answering data, fits
no model except small logistic models over the scores. The measure needs the model's weights, so it runs
with our released tool's local backends, and a user's recordings stay on their machine. The tool's other
backend sends audio to a server the user names.

## References

[1] A. Koenecke, A. S. G. Choi, K. X. Mei, H. Schellmann and M. Sloane. Careless Whisper: speech-to-text hallucination harms. FAccT 2024, pp. 1672-1681.

[2] J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt and B. Kim. Sanity checks for saliency maps. NeurIPS 2018, pp. 9505-9515.

[3] M. Grabisch and M. Roubens. An axiomatic approach to the concept of interaction among players in cooperative games. International Journal of Game Theory 28(4):547-565, 1999.

[4] L. S. Shapley. A value for n-person games. Contributions to the Theory of Games II, pp. 307-317, 1953.

[5] S. Holm. A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6, 1979.

[6] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey and I. Sutskever. Robust speech recognition via large-scale weak supervision. ICML 2023.

[7] V. Panayotov, G. Chen, D. Povey and S. Khudanpur. LibriSpeech: an ASR corpus based on public domain audio books. ICASSP 2015, pp. 5206-5210.

[8] T. Murofushi and S. Soneda. Techniques for reading fuzzy measures (III): interaction index. 9th Fuzzy System Symposium, pp. 693-696, Sapporo, 1993. In Japanese.

[9] C. Niu, Y. Wu, J. Zhu, S. Xu, K. Shum, R. Zhong, J. Song and T. Zhang. RAGTruth: a hallucination corpus for developing trustworthy retrieval-augmented language models. ACL 2024, pp. 10862-10878.

[10] J. Li, X. Cheng, W. X. Zhao, J.-Y. Nie and J.-R. Wen. HaluEval: a large-scale hallucination evaluation benchmark for large language models. EMNLP 2023, pp. 6449-6464.

[11] Qwen Team. Qwen3 technical report. arXiv:2505.09388, 2025.

[12] Microsoft. Phi-4-Mini technical report: compact yet powerful multimodal language models via Mixture-of-LoRAs. arXiv:2503.01743, 2025.

[13] M. Grabisch, J.-L. Marichal and M. Roubens. Equivalent representations of set functions. Mathematics of Operations Research 25(2):157-178, 2000.

[14] J. Li, W. Monroe and D. Jurafsky. Understanding neural networks through representation erasure. arXiv:1612.08220, 2016.

[15] V. Petsiuk, A. Das and K. Saenko. RISE: randomized input sampling for explanation of black-box models. BMVC 2018.

## Appendix A: every pre-registered test

Each row is one test of `paper/prereg.md` on the test split with the primary operators: the difference in AUROC it
tests, its interval, the one-sided bootstrap p-value and the Holm-adjusted p-value over the whole family. A test
is not testable when fewer test recordings hold the class than the pre-registration asks for. The same tests
under every other operator are in `paper/results/tests__test.json`.

| test | difference | {{facts.json:constants.stats.interval_level|.0%}} interval | p | Holm p | holds |
|---|---|---|---|---|---|
| {{tests__test.json:tests.0.id|}} | {{tests__test.json:tests.0.statistic|+.3f}} | {{tests__test.json:tests.0.ci.0|+.3f}} to {{tests__test.json:tests.0.ci.1|+.3f}} | {{tests__test.json:tests.0.p|.4f}} | {{tests__test.json:tests.0.p_holm|.4f}} | {{tests__test.json:tests.0.holds|}} |
| {{tests__test.json:tests.1.id|}} | {{tests__test.json:tests.1.statistic|+.3f}} | {{tests__test.json:tests.1.ci.0|+.3f}} to {{tests__test.json:tests.1.ci.1|+.3f}} | {{tests__test.json:tests.1.p|.4f}} | {{tests__test.json:tests.1.p_holm|.4f}} | {{tests__test.json:tests.1.holds|}} |
| {{tests__test.json:tests.2.id|}} | {{tests__test.json:tests.2.statistic|+.3f}} | {{tests__test.json:tests.2.ci.0|+.3f}} to {{tests__test.json:tests.2.ci.1|+.3f}} | {{tests__test.json:tests.2.p|.4f}} | {{tests__test.json:tests.2.p_holm|.4f}} | {{tests__test.json:tests.2.holds|}} |
| {{tests__test.json:tests.3.id|}} | {{tests__test.json:tests.3.statistic|+.3f}} | {{tests__test.json:tests.3.ci.0|+.3f}} to {{tests__test.json:tests.3.ci.1|+.3f}} | {{tests__test.json:tests.3.p|.4f}} | {{tests__test.json:tests.3.p_holm|.4f}} | {{tests__test.json:tests.3.holds|}} |
| {{tests__test.json:tests.4.id|}} | {{tests__test.json:tests.4.statistic|+.3f}} | {{tests__test.json:tests.4.ci.0|+.3f}} to {{tests__test.json:tests.4.ci.1|+.3f}} | {{tests__test.json:tests.4.p|.4f}} | {{tests__test.json:tests.4.p_holm|.4f}} | {{tests__test.json:tests.4.holds|}} |
| {{tests__test.json:tests.5.id|}} | {{tests__test.json:tests.5.statistic|+.3f}} | {{tests__test.json:tests.5.ci.0|+.3f}} to {{tests__test.json:tests.5.ci.1|+.3f}} | {{tests__test.json:tests.5.p|.4f}} | {{tests__test.json:tests.5.p_holm|.4f}} | {{tests__test.json:tests.5.holds|}} |
| {{tests__test.json:tests.6.id|}} | {{tests__test.json:tests.6.statistic|+.3f}} | {{tests__test.json:tests.6.ci.0|+.3f}} to {{tests__test.json:tests.6.ci.1|+.3f}} | {{tests__test.json:tests.6.p|.4f}} | {{tests__test.json:tests.6.p_holm|.4f}} | {{tests__test.json:tests.6.holds|}} |
| {{tests__test.json:tests.7.id|}} | {{tests__test.json:tests.7.statistic|+.3f}} | {{tests__test.json:tests.7.ci.0|+.3f}} to {{tests__test.json:tests.7.ci.1|+.3f}} | {{tests__test.json:tests.7.p|.4f}} | {{tests__test.json:tests.7.p_holm|.4f}} | {{tests__test.json:tests.7.holds|}} |
| {{tests__test.json:tests.8.id|}} | {{tests__test.json:tests.8.statistic|+.3f}} | {{tests__test.json:tests.8.ci.0|+.3f}} to {{tests__test.json:tests.8.ci.1|+.3f}} | {{tests__test.json:tests.8.p|.4f}} | {{tests__test.json:tests.8.p_holm|.4f}} | {{tests__test.json:tests.8.holds|}} |
| {{tests__test.json:tests.9.id|}} | not testable | | | | |
| {{tests__test.json:tests.10.id|}} | not testable | | | | |
| {{tests__test.json:tests.11.id|}} | not testable | | | | |
| {{tests__test.json:tests.12.id|}} | {{tests__test.json:tests.12.statistic|+.3f}} | {{tests__test.json:tests.12.ci.0|+.3f}} to {{tests__test.json:tests.12.ci.1|+.3f}} | {{tests__test.json:tests.12.p|.4f}} | {{tests__test.json:tests.12.p_holm|.4f}} | {{tests__test.json:tests.12.holds|}} |
| {{tests__test.json:tests.13.id|}} | {{tests__test.json:tests.13.statistic|+.3f}} | {{tests__test.json:tests.13.ci.0|+.3f}} to {{tests__test.json:tests.13.ci.1|+.3f}} | {{tests__test.json:tests.13.p|.4f}} | {{tests__test.json:tests.13.p_holm|.4f}} | {{tests__test.json:tests.13.holds|}} |
| {{tests__test.json:tests.14.id|}} | {{tests__test.json:tests.14.statistic|+.3f}} | {{tests__test.json:tests.14.ci.0|+.3f}} to {{tests__test.json:tests.14.ci.1|+.3f}} | {{tests__test.json:tests.14.p|.4f}} | {{tests__test.json:tests.14.p_holm|.4f}} | {{tests__test.json:tests.14.holds|}} |
| {{tests__test.json:tests.15.id|}} | {{tests__test.json:tests.15.statistic|+.3f}} | {{tests__test.json:tests.15.ci.0|+.3f}} to {{tests__test.json:tests.15.ci.1|+.3f}} | {{tests__test.json:tests.15.p|.4f}} | {{tests__test.json:tests.15.p_holm|.4f}} | {{tests__test.json:tests.15.holds|}} |
| {{tests__test.json:tests.16.id|}} | {{tests__test.json:tests.16.statistic|+.3f}} | {{tests__test.json:tests.16.ci.0|+.3f}} to {{tests__test.json:tests.16.ci.1|+.3f}} | {{tests__test.json:tests.16.p|.4f}} | {{tests__test.json:tests.16.p_holm|.4f}} | {{tests__test.json:tests.16.holds|}} |
| {{tests__test.json:tests.17.id|}} | {{tests__test.json:tests.17.statistic|+.3f}} | {{tests__test.json:tests.17.ci.0|+.3f}} to {{tests__test.json:tests.17.ci.1|+.3f}} | {{tests__test.json:tests.17.p|.4f}} | {{tests__test.json:tests.17.p_holm|.4f}} | {{tests__test.json:tests.17.holds|}} |
| {{tests__test.json:tests.18.id|}} | not testable | | | | |
| {{tests__test.json:tests.19.id|}} | not testable | | | | |
| {{tests__test.json:tests.20.id|}} | not testable | | | | |
| {{tests__test.json:tests.21.id|}} | {{tests__test.json:tests.21.statistic|+.3f}} | {{tests__test.json:tests.21.ci.0|+.3f}} to {{tests__test.json:tests.21.ci.1|+.3f}} | {{tests__test.json:tests.21.p|.4f}} | {{tests__test.json:tests.21.p_holm|.4f}} | {{tests__test.json:tests.21.holds|}} |
| {{tests__test.json:tests.22.id|}} | {{tests__test.json:tests.22.statistic|+.3f}} | {{tests__test.json:tests.22.ci.0|+.3f}} to {{tests__test.json:tests.22.ci.1|+.3f}} | {{tests__test.json:tests.22.p|.4f}} | {{tests__test.json:tests.22.p_holm|.4f}} | {{tests__test.json:tests.22.holds|}} |
| {{tests__test.json:tests.23.id|}} | {{tests__test.json:tests.23.statistic|+.3f}} | {{tests__test.json:tests.23.ci.0|+.3f}} to {{tests__test.json:tests.23.ci.1|+.3f}} | {{tests__test.json:tests.23.p|.4f}} | {{tests__test.json:tests.23.p_holm|.4f}} | {{tests__test.json:tests.23.holds|}} |
| {{tests__test.json:tests.24.id|}} | {{tests__test.json:tests.24.statistic|+.3f}} | {{tests__test.json:tests.24.ci.0|+.3f}} to {{tests__test.json:tests.24.ci.1|+.3f}} | {{tests__test.json:tests.24.p|.4f}} | {{tests__test.json:tests.24.p_holm|.4f}} | {{tests__test.json:tests.24.holds|}} |
| {{tests__test.json:tests.25.id|}} | {{tests__test.json:tests.25.statistic|+.3f}} | {{tests__test.json:tests.25.ci.0|+.3f}} to {{tests__test.json:tests.25.ci.1|+.3f}} | {{tests__test.json:tests.25.p|.4f}} | {{tests__test.json:tests.25.p_holm|.4f}} | {{tests__test.json:tests.25.holds|}} |
| {{tests__test.json:tests.26.id|}} | {{tests__test.json:tests.26.statistic|+.3f}} | {{tests__test.json:tests.26.ci.0|+.3f}} to {{tests__test.json:tests.26.ci.1|+.3f}} | {{tests__test.json:tests.26.p|.4f}} | {{tests__test.json:tests.26.p_holm|.4f}} | {{tests__test.json:tests.26.holds|}} |
| {{tests__test.json:tests.27.id|}} | {{tests__test.json:tests.27.statistic|+.3f}} | {{tests__test.json:tests.27.ci.0|+.3f}} to {{tests__test.json:tests.27.ci.1|+.3f}} | {{tests__test.json:tests.27.p|.4f}} | {{tests__test.json:tests.27.p_holm|.4f}} | {{tests__test.json:tests.27.holds|}} |
| {{tests__test.json:tests.28.id|}} | {{tests__test.json:tests.28.statistic|+.3f}} | {{tests__test.json:tests.28.ci.0|+.3f}} to {{tests__test.json:tests.28.ci.1|+.3f}} | {{tests__test.json:tests.28.p|.4f}} | {{tests__test.json:tests.28.p_holm|.4f}} | {{tests__test.json:tests.28.holds|}} |
| {{tests__test.json:tests.29.id|}} | {{tests__test.json:tests.29.statistic|+.3f}} | {{tests__test.json:tests.29.ci.0|+.3f}} to {{tests__test.json:tests.29.ci.1|+.3f}} | {{tests__test.json:tests.29.p|.4f}} | {{tests__test.json:tests.29.p_holm|.4f}} | {{tests__test.json:tests.29.holds|}} |
| {{tests__test.json:tests.30.id|}} | {{tests__test.json:tests.30.statistic|+.3f}} | {{tests__test.json:tests.30.ci.0|+.3f}} to {{tests__test.json:tests.30.ci.1|+.3f}} | {{tests__test.json:tests.30.p|.4f}} | {{tests__test.json:tests.30.p_holm|.4f}} | {{tests__test.json:tests.30.holds|}} |
| {{tests__test.json:tests.31.id|}} | {{tests__test.json:tests.31.statistic|+.3f}} | {{tests__test.json:tests.31.ci.0|+.3f}} to {{tests__test.json:tests.31.ci.1|+.3f}} | {{tests__test.json:tests.31.p|.4f}} | {{tests__test.json:tests.31.p_holm|.4f}} | {{tests__test.json:tests.31.holds|}} |
| {{tests__test.json:tests.32.id|}} | {{tests__test.json:tests.32.statistic|+.3f}} | {{tests__test.json:tests.32.ci.0|+.3f}} to {{tests__test.json:tests.32.ci.1|+.3f}} | {{tests__test.json:tests.32.p|.4f}} | {{tests__test.json:tests.32.p_holm|.4f}} | {{tests__test.json:tests.32.holds|}} |
| {{tests__test.json:tests.33.id|}} | {{tests__test.json:tests.33.statistic|+.3f}} | {{tests__test.json:tests.33.ci.0|+.3f}} to {{tests__test.json:tests.33.ci.1|+.3f}} | {{tests__test.json:tests.33.p|.4f}} | {{tests__test.json:tests.33.p_holm|.4f}} | {{tests__test.json:tests.33.holds|}} |
| {{tests__test.json:tests.34.id|}} | {{tests__test.json:tests.34.statistic|+.3f}} | {{tests__test.json:tests.34.ci.0|+.3f}} to {{tests__test.json:tests.34.ci.1|+.3f}} | {{tests__test.json:tests.34.p|.4f}} | {{tests__test.json:tests.34.p_holm|.4f}} | {{tests__test.json:tests.34.holds|}} |
| {{tests__test.json:tests.35.id|}} | {{tests__test.json:tests.35.statistic|+.3f}} | {{tests__test.json:tests.35.ci.0|+.3f}} to {{tests__test.json:tests.35.ci.1|+.3f}} | {{tests__test.json:tests.35.p|.4f}} | {{tests__test.json:tests.35.p_holm|.4f}} | {{tests__test.json:tests.35.holds|}} |
| {{tests__test.json:tests.36.id|}} | {{tests__test.json:tests.36.statistic|+.3f}} | {{tests__test.json:tests.36.ci.0|+.3f}} to {{tests__test.json:tests.36.ci.1|+.3f}} | {{tests__test.json:tests.36.p|.4f}} | {{tests__test.json:tests.36.p_holm|.4f}} | {{tests__test.json:tests.36.holds|}} |
| {{tests__test.json:tests.37.id|}} | {{tests__test.json:tests.37.statistic|+.3f}} | {{tests__test.json:tests.37.ci.0|+.3f}} to {{tests__test.json:tests.37.ci.1|+.3f}} | {{tests__test.json:tests.37.p|.4f}} | {{tests__test.json:tests.37.p_holm|.4f}} | {{tests__test.json:tests.37.holds|}} |
| {{tests__test.json:tests.38.id|}} | {{tests__test.json:tests.38.statistic|+.3f}} | {{tests__test.json:tests.38.ci.0|+.3f}} to {{tests__test.json:tests.38.ci.1|+.3f}} | {{tests__test.json:tests.38.p|.4f}} | {{tests__test.json:tests.38.p_holm|.4f}} | {{tests__test.json:tests.38.holds|}} |
| {{tests__test.json:tests.39.id|}} | {{tests__test.json:tests.39.statistic|+.3f}} | {{tests__test.json:tests.39.ci.0|+.3f}} to {{tests__test.json:tests.39.ci.1|+.3f}} | {{tests__test.json:tests.39.p|.4f}} | {{tests__test.json:tests.39.p_holm|.4f}} | {{tests__test.json:tests.39.holds|}} |
| {{tests__test.json:tests.40.id|}} | {{tests__test.json:tests.40.statistic|+.3f}} | {{tests__test.json:tests.40.ci.0|+.3f}} to {{tests__test.json:tests.40.ci.1|+.3f}} | {{tests__test.json:tests.40.p|.4f}} | {{tests__test.json:tests.40.p_holm|.4f}} | {{tests__test.json:tests.40.holds|}} |
| {{tests__test.json:tests.41.id|}} | {{tests__test.json:tests.41.statistic|+.3f}} | {{tests__test.json:tests.41.ci.0|+.3f}} to {{tests__test.json:tests.41.ci.1|+.3f}} | {{tests__test.json:tests.41.p|.4f}} | {{tests__test.json:tests.41.p_holm|.4f}} | {{tests__test.json:tests.41.holds|}} |
| {{tests__test.json:tests.42.id|}} | {{tests__test.json:tests.42.statistic|+.3f}} | {{tests__test.json:tests.42.ci.0|+.3f}} to {{tests__test.json:tests.42.ci.1|+.3f}} | {{tests__test.json:tests.42.p|.4f}} | {{tests__test.json:tests.42.p_holm|.4f}} | {{tests__test.json:tests.42.holds|}} |
| {{tests__test.json:tests.43.id|}} | {{tests__test.json:tests.43.statistic|+.3f}} | {{tests__test.json:tests.43.ci.0|+.3f}} to {{tests__test.json:tests.43.ci.1|+.3f}} | {{tests__test.json:tests.43.p|.4f}} | {{tests__test.json:tests.43.p_holm|.4f}} | {{tests__test.json:tests.43.holds|}} |
