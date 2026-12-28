# AYL for the voice: a spoken concealed-information test with explanations per answer

Research design written 2026-12-27 on `waysV2`. Status, later that day: the card test is built and validated, see
`docs-src/ayl.md` and `docs/dev/ayl-report.md`. Not built from this design: forced alignment, filled pauses found
through an empty transcript, voice-quality measures, the full and phone modes, and the audit by speaker with WAYS
erasure (the audit used case groups and feature erasure). Stage 0 runs live, records nothing and needs no written
card. The open choices in section 8 are decided. Every
number comes from the notes in `research/notes/`, which give the primary source and how much of it was read:
`ayl-behaviour.md` (psychology of deception cues), `ayl-neuro.md` (brain, speech production and voice physiology),
`ayl-acoustics.md` (measures, tools, licences, open data) and `voice-deception.md` (datasets, machine results, law).

## 1. What the evidence allows

There is no lie-specific signal in the voice. Lying adds mental work, mostly working memory and holding back the
true answer, and sometimes arousal. Both move the voice a little, but honest people who fear not being believed
show the same changes (ayl-neuro, sections 6 and 7).

* In real deception studies the timing cues are close to zero: response latency d = 0.02 over 32 estimates, silent
  pauses 0.01, filled pauses 0.00, speaking rate 0.07. Pitch rises by d = 0.21, and only when the liar is
  motivated (DePaulo et al. 2003, tables read, in ayl-behaviour). Luke 2019 argues even these are inflated.
* Commercial voice stress analysers scored at chance in every independent test found (several read as abstracts only), and the 8 to 12 Hz
  "microtremor" they rely on is unsupported at each step (ayl-neuro, section 4).
* Machine models on audio alone score 51 to 54 percent across datasets (voice-deception, section 1, read from a page
  summary).

The concealed information test (CIT) works much better. A person is asked about one detail they know
(the probe) among matched alternatives they do not (irrelevants), and each person is compared with themselves.
With skin conductance, breathing, heart rate or EEG the effect sizes run from d = 0.89 to 1.89, and across reaction-time
tests of deception d = 1.05 over 114 studies after a bias correction (ayl-behaviour, section 4). Two limits come with
it. It detects recognition of a detail, not lying in general. And a second meta-analysis of 17 studies found that
reaction-time measures are susceptible to countermeasures.

The spoken version is almost untested. One 2026 study had people pick a card and answer spoken questions about it.
Mean response time was 1112 ms when revealing the card, 1930 ms when faking and 2134 ms when concealing, and the
authors write that "Response time therefore appears to be the most reliable indicator of deception in verbal
contexts" (Foucher and Huckauf, PLOS ONE 2026, e0361498, checked at the journal page on 2026-12-27). No study found
in these searches measured the pitch, loudness or voice quality of spoken denials across probe and irrelevant
items.

## 2. The new technique

AYL-voice runs a spoken CIT and explains its result per answer.

1. Same word every time. The person answers "no" to every item. The words are then fixed by design, so any
   difference between probe and irrelevant answers sits in timing and voice. This removes the confound that sinks
   most deception datasets, where models turn out to read the words, the speaker or the recording.
2. Matched items, many trials. Each question set has one probe and four or more matched irrelevants, at least
   20 answers per item type, in random order.
3. Measures per answer, aligned with WAYS.
   * Onset latency from the end of the question to the start of the voice. Silero VAD finds the voice, the onset
     is refined on the waveform, and forced alignment places the word. Whisper's own word times run about 150 ms
     early, so they are not used for timing (ayl-acoustics, section 2).
   * Answer duration and filled pauses, where the VAD hears voice but the transcript is empty.
   * Pitch in semitones against the speaker's median in the same session (librosa pYIN).
   * Loudness as change within the session.
   * Voice quality (jitter, shimmer, CPP) only from lossless recordings at 44.1 kHz or more, because these measures
     move with the microphone, the codec and automatic gain control (ayl-acoustics, section 1).
4. Score. For each measure, the person's probe answers are compared with their own irrelevant answers as a
   standardised difference with a bootstrap interval. The rule that combines measures is fixed before any data.
5. Explanation. WAYS erases or edits each answer in turn and reports how the score changes. It also edits the
   voice: pitch flattened, timing set back to the speaker's median, noise added. The report says which answers and
   which measure carry the difference. Whole answers and voice edits are used instead of 100 ms patches, because
   patch attributions for speech classifiers change from one training run to the next (ayl-acoustics, section 6).

What it reports is a within-person difference between one item and matched ones, with its uncertainty. It never
reports "lying" or "truth".

## 3. Tests that could prove it wrong

Stage 0, a pilot with one consenting person (the maintainer). It only tests the measurement chain, not the
method. In a card test, the person picks one of six cards in secret and writes it down. A script asks "Was it the
three?" and so on, 30 rounds in random order, and records each "no". The check is that onset latency is measured to
a few milliseconds and that a probe-irrelevant difference can be computed at all. A single person proves nothing
about validity.

Stage 1, a pre-registered study. At least 30 consented participants do a mock event. Half know the probe details
and half do not. The primary outcome is how well the within-person latency difference separates the two groups
(AUROC with a 95 percent interval). Pitch and loudness are secondary. Each is compared against chance and against a
key-press version of the same test. If the interval for spoken latency includes 0.5, that null result is the
finding and is published as one. A countermeasure arm comes after that.

## 4. A second track that can start without new recordings

This track audits what existing deception classifiers rely on. The Real-life Trial set (121 clips) is the only
deception set that downloads without paperwork. It shows real, identifiable people and has no speaker IDs. Secondary
sources report that 78.6 percent of the men's clips are truthful against 35.3 percent of the women's (ayl-behaviour,
section 6, not checked at the primary source). Train
audio, text and combined classifiers with splits by speaker. Then use WAYS word erasure and voice edits, with
positive controls, to measure whether each decision rests on the voice, the words or a shortcut such as sex or the
recording. The data stays on this machine and is never redistributed.

## 5. Measurement stack

| Part | Tool | Licence | Status |
|---|---|---|---|
| Voice activity | Silero VAD | MIT | dependency |
| Pitch | librosa pYIN | ISC | dependency |
| Word timing | Montreal Forced Aligner, or torchaudio forced_align with wav2vec2-base-960h | MIT code (model CC BY 4.0), BSD-2 with Apache-2.0 weights | dependency |
| Transcript | Whisper through WAYS | MIT | already in WAYS |
| Reference checks | openSMILE, Praat and Parselmouth | non-commercial research, GPL-3 | optional, outside the package |
| Not used | MMS aligner weights | CC BY-NC 4.0 | excluded |

Full mode needs lossless audio at 44.1 kHz or more, a signal-to-noise ratio of at least 30 dB, a headset at a fixed
distance and automatic gain control off. Phone mode keeps only pitch, timing and loudness within the session.

## 6. Rules the library keeps

* No verdict. It reports differences with intervals, never "lie" or "truth".
* It shows the base-rate arithmetic. At 70 percent sensitivity and specificity and one statement in ten a lie, only
  about 21 percent of flagged statements are lies.
* It says what it measures (a reaction to one item against matched ones), not intent.
* The law. The US Employee Polygraph Protection Act counts a voice stress analyser as a lie detector (29 U.S.C.
  2001(3)) and limits how employers may use one. AYL's docs call it a research tool that is not validated for
  decisions about people.
* Recordings of people only with informed consent, and nothing identifiable goes into the repository.

## 7. The text side

The same source split carries over to a language model's response. For each word it measures how much comes from
the given passages, the question and the model's own earlier words, with the pairwise interactions. No published
method was found that does this per word with exact Shapley values and interactions, shared across speech and text
(llm-attribution, section 2). The first experiment crosses facts the model knows with facts only the passage holds,
on Qwen3-4B and then Phi-4-mini-instruct. The pre-registered test is whether the sign of the context-by-question
interaction separates "already known" from "only in the passage" better than entropy and plain leave-one-out. If it
fails on both models, the tool ships as a plain source split. Catching a model's lies directly is not feasible yet,
because every published lie detector drops sharply on models trained to lie (llm-attribution, section 4).

## 8. Open choices for the maintainer

1. Stage 0. It needs your microphone and about 15 minutes. I write the script first.
2. Stage 1 needs participants and, done through a university, ethics approval. Whose approval, and when?
3. The audit track. It downloads the Real-life Trial set (249 MB) to this machine, never to the repository.
4. The text experiment. Its GPU cost is measured on a small pilot first.
