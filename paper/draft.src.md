# Where does a word come from? Three-source attribution of hallucinated words in speech recognition and retrieval-augmented generation

Draft. This file is the source: every number is a citation that `paper/study/render.py` fills in from a
committed result file, and `paper/claims_ledger.md` lists each one. Sections still to be written say so.

## Abstract

To be written last, from the test-split results.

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
   with exact Shapley values, pairwise interactions and three removal operators per source, implemented
   in our released tool.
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
  positions and tokens.
* Audio. The primary operator replaces the window with digital silence. Long stretches without speech are
  associated with Whisper hallucinations [1], so silence is not a neutral reference. We also replace the
  window with pink noise at the level of its own speech, and with audio of another speaker from the same
  split, both from fixed seeds.

### 2.4 Scores for a word

The primary score is $-d_A$, minus the rise in surprisal when the audio alone is taken away, which is the
measurement our released tool reports. A low value means the word does not need the audio. We report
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

## 4 Results

### 4.1 Speech

To be written when the whisper-large-v3 test scores are in.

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

The gain over length and surprisal is not a gain over every signal the model offers. Entropy, which the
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
decoder is random, a threshold committed before the check ran. Every score passed. The largest
correlation at that point was {{sanity/tables.json:randomise.after_decoder.rho_d_A|.3f}}, for the audio's leave-one-out rise.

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
precise its estimate is.

## 6 Broader impact

A per-word measure of what a model relied on can help a person who checks a transcript or a generated
answer decide where to look first, in settings such as clinical dictation where an invented sentence is
costly. The measure does not say whether a word is true. A word with little audio support can still be
right, and a word the audio supports can still be wrong. The score should direct a human check and never
stand in for one, and reading a low score as proof of a hallucination, or a high score as proof of
accuracy, would misuse it. The study uses public read speech and public question-answering data, fits
no model except small logistic models over the scores, and our released tool runs on the user's own
machine, so a user's recordings stay with them.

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
