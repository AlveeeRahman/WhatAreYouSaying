# AYL: a spoken concealed-information test

AYL ("are you lying") is a research tool that ships with WAYS. It runs a spoken card test and measures, answer by
answer, how one person's voice and timing differ between one item and matched items. It never says whether
anyone lied. No audio, transcript or log is written. Audio stays in memory, and the only file AYL writes is a
file of numbers, and only when you ask for one. The pitch library, librosa, may keep a compiled-code cache inside
its own install folder.

## Why a card test

There is no lie signal in the voice. In real deception studies the time before an answer barely differs between
lies and truths (d = 0.02 over 32 estimates), and pitch rises only a little (d = 0.21) [DePaulo et al. 2003].
People judging audio alone are right about 53 percent of the time [Bond and DePaulo 2006]. What works better is
comparing a person with themselves on matched items, as in the concealed information test. Across reaction-time
tests of deception, of which the concealed information test is one, the effect is large (d = 1.049 over 114
studies) [Suchotzki et al. 2017], and spoken answers slow down
when someone conceals a card they picked (2134 ms against 1112 ms when revealing it) [Foucher and Huckauf 2026].

In AYL's test every answer is the same word, "no". So the words never change, and any difference between the
chosen card and the others has to sit in timing and voice. A difference can come from recognising the card, from
effort or from chance. It is not a finding that anyone lied.

## Run it

```sh
pip install "whatareyousaying[ayl] @ git+https://github.com/AlveeeRahman/WhatAreYouSaying@waysV2"
ayl info
ayl card-test --rounds 20
```

Pick one of six cards in your head, then answer "no" out loud to every "Was it the ...?". At the end AYL asks which
card you picked, or you can skip that and see only the order of the cards. Use a headset. AYL reads the microphone
through `arecord`, so it needs Linux with alsa-utils installed. It warns you when a session's voice sits less than
20 dB above the background, the level below which its timing was not checked.

| Option | What it does |
|---|---|
| `--rounds` | how many times each card is asked about (default 20) |
| `--seed` | seed for the question order |
| `--device` | ALSA capture device for `arecord`, for example `hw:1,0` |
| `--no-explain` | skip the edit-based explanation |
| `--summary-out` | write numbers only, no audio and no transcript, to this file |

## What it measures

Each answer gives five numbers. They are the time from the question to the voice, the answer's length, filled-pause
candidates, pitch in semitones against your own median and loudness within the session. AYL's headline number,
fixed before any data, is the standardised difference in time to the voice between the chosen card and the other
cards, with a bootstrap interval and a permutation p-value. Length, pitch and loudness are shown beside it the same
way, and filled-pause candidates are counted. None of them is combined with the headline number.

The explanation edits the audio and measures again. Resetting every answer's timing to your median, moving every
answer's pitch to your median and adding noise each show whether a difference lived in what the edit changed.

## How well the parts were checked

Every number below comes from a script in `experiments/ayl/` and a result file in `experiments/results/ayl/` with
its provenance record.

* Timing on audio with a known onset, held-out seed. The test audio is read speech cut to start inside a loud
  vowel and synthetic vowels, with noise added digitally. A real spoken "no" starts more softly, so your own run is
  the first check on that. At 20 dB of signal over noise or better, the spread of onset
  errors within a session stays at 7.3 ms or less (95th percentile) with no codec, MP3, Opus or phone audio. At
  10 dB it grows to between 19.5 and 55.9 ms. MP3 adds a constant delay of about 70 ms, which cancels within a
  session.
* Pitch: a median error of 5 to 6 cents on vowels of known pitch.
* Filled pauses: 18 of 20 found, no false alarm in 20 answers without one.
* Scoring on simulated sessions, where answer times follow an assumed spread (log-normal, median 0.8 s): with no effect it flags 4.75 to 6 percent of sessions at the 5 percent level. With
  20 rounds it finds a 150 ms delay in 87 percent of sessions.
* Explanations: a planted 200 ms delay reads 0.87, falls to 0.00 when timing is reset and stays at 0.90 when pitch
  is moved. A planted 2-semitone rise reads 0.53, falls to minus 0.06 when pitch is moved and rises to 0.74 when timing
  is reset. A timing reset removes any delay by how it works, so the telling part is that each effect survives the
  edit aimed at the other one.
* The whole runner on a simulated microphone, with the same assumed spread of answer times: a planted 150 ms delay
  is flagged in 13 of 15 sessions, no effect in 0 of 15, with a median timing error of 3.4 ms.
* Privacy: the test suite runs a session through the runner and the full card test through the microphone reader,
  fed by a fake audio process, and fails if either writes a file (through `open`, NumPy, soundfile or wave) or opens
  a network socket. A further test checks that `--summary-out` writes only numbers.

## What the classifiers in a public deception set rest on

An audit of the Real-life Trial set (121 court clips in 33 case groups) was pre-registered in
`research/ayl/audit-prereg.md` before any scoring. A voice classifier reached an AUROC of 0.573 (95 percent interval
0.476 to 0.715), no better than chance. Erasing absolute pitch, which differs between speakers and with sex, changed
it the most, so pitch and speaker cannot be told apart here. Words reached 0.643 (0.546 to 0.751), a little above
chance. Both positive controls failed. A planted hum and a planted word were not found strongly enough. In a set this small and this noisy, the audit cannot
rule out shortcuts it did not find. That is the result, and it is why AYL measures within one person instead of
training a lie classifier.

## Limits and the law

AYL is a research tool and is not validated for decisions about people. A difference in one session is not
evidence about honesty. Base rates matter too: a detector that is right 70 percent of the time, used where one
statement in ten is a lie, flags mostly honest statements. In the United States, the Employee Polygraph Protection
Act counts a "voice stress analyzer" as a lie detector (29 U.S.C. § 2001(3)), and the Act limits how employers may
use one.

## References

* B. M. DePaulo et al. Cues to deception. Psychological Bulletin 129(1), 74-118, 2003.
* C. F. Bond and B. M. DePaulo. Accuracy of deception judgments. Personality and Social Psychology Review 10(3), 214-234, 2006.
* K. Suchotzki et al. Lying takes time: a meta-analysis on reaction time measures of deception. Psychological Bulletin 143(4), 428-453, 2017.
* V. Foucher and A. Huckauf. Effects of deception on pupils, blinks, fixations, and response times in a social interactive concealed information test. PLOS ONE, e0361498, 2026.
* V. Perez-Rosas et al. Deception detection using real-life trial data. ICMI 2015.
