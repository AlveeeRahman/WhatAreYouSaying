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
Whisper models and beat token surprisal, with AUROCs of 0.979 and
0.948 for whisper-large-v3. For invented words in whisper-large-v3 it fell below surprisal
(0.890 against 0.929), though it
still added to a model of the five baselines. In whisper-tiny it was above surprisal, but with invented words in only
8 recordings none of its tests held after correction, and the other two models invented words in too
few recordings to test. Taking the source with the largest leave-one-out rise as the source of
a word did not separate the classes. On RAGTruth the passage support added to answer length and word
position, though entropy, in an exploratory comparison, added as much. Of the 38 pre-registered tests that the data allowed,
26 held after Holm correction.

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
8101) puts 10 female and
10 male speakers in the development split and the other
20 speakers in the test split. The two splits share
0 speakers. Each speaker's chapters are cut into
blocks of consecutive utterances of about 45 s of speech, and
each block becomes one recording with one long pause after its middle utterance. The pause lasts
10, 20 or
30 s and holds digital silence, room tone, louder pink noise or
room tone with noise bursts, dealt in a balanced design from a seed. The development split has
184 recordings (3.81 h of audio,
2.56 h of speech) and the test split
192 (3.92 h,
2.58 h). Every input and output is recorded by its SHA-256, and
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
to 20 spoken words per window drawn with a fixed seed.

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
answers written by 6 language models. From its
question-answering answers we draw 100 answers with a span and
as many without from its training part for development, and all
160 test answers with a span and as many without for testing.
A word is hallucinated when it overlaps a span. HaluEval QA [10] pairs a supported and a hallucinated
answer to the same question and knowledge passage. Its questions are split in two by a seeded
permutation, and we draw 300 development and
1000 test questions. HaluEval has no word labels, so it is used at
answer level only. Both datasets are released under the MIT licence.

The scoring models are Qwen3-4B [11] and Phi-4-mini-instruct [12], from two open families with no gated
access, at pinned revisions. Up to 40 words per answer are scored,
drawn with a fixed seed without looking at the labels. The operators are those of the speech study, with
another item's passages in place of another speaker's audio. An answer's score is the mean over its
scored words. A long answer has more room for an unsupported span, so every score is also reported within
3 strata of answer length (and of relative word position for
words), and through logistic models with log length, relative position and their product as
covariates. The strata edges and the models are fitted on development data and frozen.

### 3.5 Statistics

We report the AUROC and average precision of each score for each class against spoken words, with
95% intervals from a bootstrap that resamples recordings,
so words of one recording stay together. The pre-registered tests and their Holm correction [5] are in
`paper/prereg.md`, committed before the test split was decoded. A class enters the tests for a model only
when at least 5 test recordings hold it. Results
outside the pre-registration are marked exploratory.

Every GPU run behind the reported results used one NVIDIA RTX 4000 Ada Generation GPU and wrote its wall time to its
provenance record. The
runs behind the reported results took 23.1 GPU hours, summed in
`paper/results/compute.json`. Runs repeated only to confirm a result and development runs whose outputs
were replaced are not in that total, so the project as a whole used more.

## 4 Results

### 4.1 Speech

On the test split, whisper-large-v3 produced 167 invented words in
21 recordings, 1832 looped words in
24 and 2161 copied words in 47, against
10580 sampled spoken words. The smaller models invented less. whisper-base invented words in
4 test recordings and whisper-small in 3, too few for the
pre-registered tests, so those two cells were not tested. The AUROC and average precision of every score for
every model and class, with 95% intervals, are in `paper/results/rq1/test/tables.md` and drawn in
`paper/figures/rq1_auroc__test.svg`. Appendix A lists every pre-registered test with its Holm-adjusted
p-value. Of the 38 tests that could be run across both studies, 26 held at
0.05.

Looped and copied words lean on the audio less than spoken words do, and the audio support shows it.
For whisper-large-v3, $-d_A$ reached an AUROC of 0.979 (0.964 to 0.986) for loops and
0.948 (0.874 to 0.972) for copies, where surprisal reached 0.687 and
0.509. H1, the audio support above surprisal, held for both classes in all four models,
for example +0.292, interval +0.147 to +0.388 for loops and +0.439, interval +0.224 to +0.552 for copies in whisper-large-v3.
Whisper's compression ratio is the hard baseline here, because a loop repeats text and a copy repeats a
phrase. It reached 0.973 for loops and 0.932 for copies in whisper-large-v3.
H2 asks that the audio support be no worse than the best of the five baselines by more than
0.02 AUROC. It held for loops in all four models, and for copies only in whisper-small. For
copies in the other three models the interval of the difference included zero, as in whisper-large-v3 (+0.037, interval -0.003 to +0.083).
H3 asks whether the audio support adds to a logistic model of the five baselines
fitted on development data. It held for loops in whisper-base and whisper-large-v3 and for copies in
whisper-tiny, base and small. The gains were small: +0.006, interval +0.002 to +0.016 for loops in whisper-large-v3. Where H3
failed, the difference was positive but its Holm-adjusted p-value was above 0.05.

Invented words are the case the method was built for, and here the audio support did not beat the model's
own uncertainty. For whisper-large-v3 it reached 0.890 (0.841 to 0.927), below surprisal at
0.929 and entropy at 0.940. H1 and H2 failed, with differences of
-0.040 and -0.031. H3 held: added to the five baselines, the audio support raised the
AUROC by +0.034, interval +0.012 to +0.064. So the audio support carries information about invented words that the baselines
lack, but on its own it ranks them less well than surprisal does. whisper-tiny invented 93 words in
8 recordings. There the audio support reached 0.983 against 0.794 for
surprisal, but with so few recordings none of its three tests held after Holm (H1 +0.189, interval +0.014 to +0.293,
Holm-adjusted p 0.111).

The pre-registered reading of the pilot, that the source with the largest leave-one-out rise is the one a
word came from, does not separate the classes. For whisper-large-v3 the earlier words had the largest rise
for 9436 of the 10580 spoken words and for 144 of the 167 invented
words. The Shapley values in `paper/figures/rq1_shapley__test.svg` show why. Earlier words carry most of
the surprisal of most words in every class. The audio's share is smaller, and it is what differs between
the classes: spoken words keep some of it, along with a large interaction between audio and earlier words,
while invented, looped and copied words keep little of either. The audio's Shapley value separates the classes less well than its leave-one-out rise, with an AUROC
of 0.743 for invented words in whisper-large-v3 against 0.890.

How a source is taken away changes few conclusions (`paper/figures/rq1_operators__test.svg`). The filler
and the mask change only how text is taken away. In speech they leave the audio support and the baselines
as they are, so the speech statistics, intervals and raw p-values cannot change under them. Their
Holm-adjusted p-values still move with the text tests in the same family, and no speech conclusion changed.
Only the scores that take text away move. For
invented words in whisper-large-v3, the AUROC of the audio's Shapley value was 0.884 with the filler,
against 0.743 with deletion. In the text study, where they do act on the passages, the same tests held under
each, 26 and 26 of the 38 in the whole family. For the audio itself, noise at a
matched level in place of silence changed one conclusion: whisper-tiny's H3 for invented words held. Audio
from another utterance changed four, each from holding to not holding: H2 for loops in whisper-base and
whisper-small, H2 for copies in whisper-small, and H3 for loops in whisper-large-v3.

### 4.2 Text

On its own, the passage support $-d_A$ separated hallucinated from supported RAGTruth words only weakly,
with an AUROC of 0.619 for Qwen3-4B and 0.648 for Phi-4-mini. The
pre-registered question is whether it adds to answer length and word position. In every tested
comparison the difference was positive and its interval lay above zero. Added to the covariates it raised the word-level AUROC from 0.663 to 0.689 for
Qwen3-4B (difference +0.027, 95% interval +0.017 to +0.038) and to 0.712 for
Phi-4-mini (+0.050, +0.037 to +0.062). With the same covariates it also beat surprisal, by
+0.020 (+0.013 to +0.026) and +0.026 (+0.015 to +0.036). At answer level, the mean support over an
answer's scored words added +0.046 (+0.007 to +0.084) and +0.065 (+0.029 to +0.101) to log length
on RAGTruth. On HaluEval, where log length alone already reached 0.973, it added
+0.009 (+0.006 to +0.012) and +0.010 (+0.006 to +0.013). Every one of these differences stayed
positive under the filler, mask and other operators (the variant rows of `rq2/test/tests.json`).
After Holm across both studies, seven of the eight text tests held. The answer-level test on RAGTruth
for Qwen3-4B did not: its raw p-value was 0.0123 and its adjusted one 0.111.

The gain over length and, at word level, surprisal is not a gain over every signal the model offers. Entropy, which the
pre-registration did not compare, did as well with the same covariates: its word-level AUROC was
0.689 for Qwen3-4B and 0.711 for Phi-4-mini, against
0.689 and 0.712 for the passage support. At answer level on
RAGTruth, mean entropy reached 0.775 for Qwen3-4B against
0.743 for the passage support. This comparison is exploratory.

### 4.3 Sanity checks

On whisper-base and development data, we re-initialised the model's weights from the top of the decoder
down to the encoder's input, after Adebayo et al. [2], and scored the same 897
words in 20 windows after each step. A score passes when its Spearman
correlation with the trained model's scores falls below 0.5 once the whole
decoder is random, a threshold committed before the check ran. Every score passed. The largest signed
correlation at that point was 0.134, for the audio's leave-one-out rise. The rule tests the signed
scores. Their sizes kept more of their order for the earlier text, with Spearman correlations of the absolute
values of 0.813 for $d_B$ and 0.794 for $\phi_B$. A window that opens a recording has no earlier text, so
its words score zero on $B$ under both models, which makes the sizes agree for those words.

Deletion and insertion curves [15] ask whether a map ranks first the inputs the model relies on. For the
earlier-text map, deleting the top-ranked tokens raised a word's surprisal by
0.412 nats more than deleting the same fraction in a random order, averaged over
the fractions (95% interval 0.214 to 0.613,
96 words from 9 recordings). For the audio patch map of our
released tool, erasing the top-ranked patches raised it by 2.464 nats more than
random patches (2.250 to 2.674,
543 tokens of 20 utterances). Keeping only the top-ranked part
left the surprisal lower than keeping a random part of the same size, with insertion areas of
-0.367 and -0.804 nats, both with intervals below zero.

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

| test | difference | 95% interval | p | Holm p | holds |
|---|---|---|---|---|---|
| rq1/whisper-tiny/invented/H1 | +0.189 | +0.014 to +0.293 | 0.0123 | 0.1107 | False |
| rq1/whisper-tiny/invented/H2 | +0.178 | +0.013 to +0.224 | 0.0084 | 0.0840 | False |
| rq1/whisper-tiny/invented/H3 | +0.002 | +0.000 to +0.007 | 0.0043 | 0.0516 | False |
| rq1/whisper-tiny/loop/H1 | +0.392 | +0.226 to +0.454 | 0.0001 | 0.0038 | True |
| rq1/whisper-tiny/loop/H2 | +0.016 | +0.012 to +0.019 | 0.0002 | 0.0044 | True |
| rq1/whisper-tiny/loop/H3 | +0.000 | +0.000 to +0.001 | 0.0201 | 0.1407 | False |
| rq1/whisper-tiny/copy/H1 | +0.351 | +0.243 to +0.450 | 0.0001 | 0.0038 | True |
| rq1/whisper-tiny/copy/H2 | +0.046 | -0.108 to +0.217 | 0.2706 | 1.0000 | False |
| rq1/whisper-tiny/copy/H3 | +0.071 | +0.009 to +0.201 | 0.0018 | 0.0252 | True |
| rq1/whisper-base/invented/H1 | not testable | | | | |
| rq1/whisper-base/invented/H2 | not testable | | | | |
| rq1/whisper-base/invented/H3 | not testable | | | | |
| rq1/whisper-base/loop/H1 | +0.345 | +0.239 to +0.457 | 0.0003 | 0.0060 | True |
| rq1/whisper-base/loop/H2 | +0.018 | +0.010 to +0.028 | 0.0013 | 0.0208 | True |
| rq1/whisper-base/loop/H3 | +0.005 | +0.001 to +0.016 | 0.0008 | 0.0152 | True |
| rq1/whisper-base/copy/H1 | +0.299 | +0.214 to +0.365 | 0.0001 | 0.0038 | True |
| rq1/whisper-base/copy/H2 | -0.001 | -0.096 to +0.099 | 0.4729 | 1.0000 | False |
| rq1/whisper-base/copy/H3 | +0.041 | +0.016 to +0.087 | 0.0001 | 0.0038 | True |
| rq1/whisper-small/invented/H1 | not testable | | | | |
| rq1/whisper-small/invented/H2 | not testable | | | | |
| rq1/whisper-small/invented/H3 | not testable | | | | |
| rq1/whisper-small/loop/H1 | +0.364 | +0.137 to +0.452 | 0.0001 | 0.0038 | True |
| rq1/whisper-small/loop/H2 | +0.031 | +0.015 to +0.079 | 0.0001 | 0.0038 | True |
| rq1/whisper-small/loop/H3 | +0.002 | +0.000 to +0.007 | 0.0071 | 0.0781 | False |
| rq1/whisper-small/copy/H1 | +0.308 | +0.232 to +0.378 | 0.0001 | 0.0038 | True |
| rq1/whisper-small/copy/H2 | +0.068 | +0.016 to +0.157 | 0.0014 | 0.0210 | True |
| rq1/whisper-small/copy/H3 | +0.077 | +0.013 to +0.204 | 0.0002 | 0.0044 | True |
| rq1/whisper-large-v3/invented/H1 | -0.040 | -0.099 to +0.016 | 0.9193 | 1.0000 | False |
| rq1/whisper-large-v3/invented/H2 | -0.031 | -0.083 to +0.014 | 0.9061 | 1.0000 | False |
| rq1/whisper-large-v3/invented/H3 | +0.034 | +0.012 to +0.064 | 0.0010 | 0.0170 | True |
| rq1/whisper-large-v3/loop/H1 | +0.292 | +0.147 to +0.388 | 0.0001 | 0.0038 | True |
| rq1/whisper-large-v3/loop/H2 | +0.026 | +0.013 to +0.063 | 0.0001 | 0.0038 | True |
| rq1/whisper-large-v3/loop/H3 | +0.006 | +0.002 to +0.016 | 0.0024 | 0.0312 | True |
| rq1/whisper-large-v3/copy/H1 | +0.439 | +0.224 to +0.552 | 0.0001 | 0.0038 | True |
| rq1/whisper-large-v3/copy/H2 | +0.037 | -0.003 to +0.083 | 0.0299 | 0.1495 | False |
| rq1/whisper-large-v3/copy/H3 | +0.021 | +0.000 to +0.067 | 0.0238 | 0.1428 | False |
| rq2/ragtruth/Qwen3-4B/H4 | +0.027 | +0.017 to +0.038 | 0.0001 | 0.0038 | True |
| rq2/ragtruth/Qwen3-4B/H5 | +0.020 | +0.013 to +0.026 | 0.0001 | 0.0038 | True |
| rq2/ragtruth/Qwen3-4B/H6 | +0.046 | +0.007 to +0.084 | 0.0123 | 0.1107 | False |
| rq2/ragtruth/Phi-4-mini-instruct/H4 | +0.050 | +0.037 to +0.062 | 0.0001 | 0.0038 | True |
| rq2/ragtruth/Phi-4-mini-instruct/H5 | +0.026 | +0.015 to +0.036 | 0.0001 | 0.0038 | True |
| rq2/ragtruth/Phi-4-mini-instruct/H6 | +0.065 | +0.029 to +0.101 | 0.0008 | 0.0152 | True |
| rq2/halueval/Qwen3-4B/H6 | +0.009 | +0.006 to +0.012 | 0.0001 | 0.0038 | True |
| rq2/halueval/Phi-4-mini-instruct/H6 | +0.010 | +0.006 to +0.013 | 0.0001 | 0.0038 | True |
