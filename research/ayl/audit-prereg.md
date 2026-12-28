# Pre-registration: what deception classifiers rely on in the Real-life Trial set

Committed on 2026-12-27 before any classifier was trained or scored on this set. Nothing below changes after this
commit, and any later change gets a dated note.

## Data

The Real-life Trial set (Perez-Rosas et al. 2015): 121 clips, 61 labelled deceptive and 60 truthful from court
outcomes, with transcripts. It stays in an ignored cache on this machine and is never redistributed. No face,
speaker-identity or demographic model is run on it. Clips are grouped by the case named in the dataset's README.
The names are turned into opaque hashes when read and never printed or stored. This gives 32 case groups, and
every fold of every test keeps a case whole.

## Classifiers

All are L2-regularised logistic regressions (C = 1.0, balanced class weights) with five-fold cross-validation
grouped by case. Out-of-fold scores are pooled.

* Voice. Clip-level measures computed by AYL from the audio: median pitch and pitch spread in semitones,
  loudness spread, speech fraction, pause rate, mean pause length, and the share of voiced regions that are
  filled-pause candidates.
* Words. TF-IDF of word unigrams and bigrams from the dataset's transcripts.
* Fused. Both feature sets side by side.
* Channel. Measures of the recording, not the person, from the non-speech stretches only: noise floor, spectral
  slope, spectral roll-off and level of the stretches between speech.

## Questions and tests

Every AUROC gets a 95 percent interval from 2,000 bootstrap resamples of cases (seed 505).

1. Does each classifier separate the labels? Reported as AUROC with its interval. An interval that includes 0.5
   means no evidence of separation.
2. Does the voice classifier rest on pitch, on timing or on loudness? Each feature group is replaced by its
   training-fold mean in turn (erasure), and the drop in AUROC is reported with its interval.
3. Does the words classifier rest on filled pauses? The tokens "um", "uh", "ah" and "er" and the ellipsis marks
   are erased from every transcript before scoring, and the drop in AUROC is reported.
4. Does the recording alone predict the label? If the channel classifier's interval lies above 0.5, the set has
   a recording shortcut, and any classifier using audio can exploit it.
5. Positive control. A 50 Hz hum at 30 dB below the speech level is added to every deceptive clip. The audit
   passes this control only if the channel classifier then reaches an AUROC above 0.9 and erasing the band below
   80 Hz brings it back within 0.05 of its value without the hum. A second control adds the word "indeed" to every
   deceptive transcript. The words classifier must then exceed 0.9, and erasing that token must undo it.

## What counts as a result

All five answers are reported, including null ones. Nothing here is a lie detector. The question is what the
decisions of such classifiers rest on, in a small set with known confounds: speakers repeat within cases, and
truthful exoneree clips come from different sources.

## Departures, noted on 2026-12-27 after scoring

* One clip has no entry in the dataset's README, so it forms its own group, and there are 33 case groups, not 32.
* Question 2 also erased a fourth voice group, the filled-pause share, next to pitch, timing and loudness. That
  group was not named above, so its result is exploratory.
* For the hum control, "its value without the hum" was computed as the channel classifier on high-passed audio
  without the hum. Against the unfiltered value the comparison passes as well, and the control fails either way,
  because the classifier with the hum did not reach 0.9.
