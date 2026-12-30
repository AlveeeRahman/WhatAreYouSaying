# Synthetic and planted speech cues for training or testing deception and paralinguistic models, and transfer to real speech

Research date: 2026-12-30. Literature only. Nothing was run or installed.
Builds on two earlier notes: `ayl-acoustics.md` (measurement, PodcastFillers, Wagner TTS control) and `invented-words-asr.md`. Their content is not repeated here.

Marks used on every claim:
- **VERIFIED (what was read)**: checked at the primary source. The bracket says which part was read.
- **UNVERIFIED (why)**: from a search summary, a secondary source or an abstract only.

Sources that were blocked or unreadable in this session: PMC pages (browser check), the Interspeech 2017 Gálvez et al. PDF (not fetched, abstract page only), and the Journal of Cognition 2018 Loy et al. paper (not fetched).

---

## Q1. Does pre-training or training on synthetic prosodic or disfluency cues help real paralinguistic tasks with small data? Any measured transfer?

### Takeaway
Yes, in neighbouring tasks, with a gap. Synthetic data helps most when it is mixed with some real data. Models trained only on synthetic data do clearly worse on real speech. The one measured synthetic-only to real test found (dysfluency, aphasia speech) reached 46% to 54% average accuracy. TTS-made data beat waveform-edited data there. No such measurement exists for deception.

### Cited Findings
- **AADD (the recipe being copied).**
  - Whisper-small encoder (about 88 M parameters), weighted sum of all encoder layers, a conv head, and 12 independent sigmoid outputs per 20 ms frame.
  - Input is an 80x800 log-mel over 8 s sliding windows.
  - Degradations are synthesised onto LibriSpeech and Russian LibriSpeech, with MUSAN noise and music, RIRS_NOISES and MIT IR survey room responses.
  - v3.1 adds a fine-tune on real environmental noise (FSD50K, CC0 and CC BY clips only).
  - Labels appear to come from known insertion times ("inserted at known times" in the demo). The labelling code and the loss were not described on the page.
  - Real-recording results: VoiceBank-DEMAND noise ROC-AUC 0.992; DNS 2020 dev-test noise 0.998 and reverberation 1.000; Dynamic-SUPERB noise 0.992.
  - Synthetic held-out frame macro-AP: 0.955 for English, 0.960 for Russian.
  - The author states that only noise and reverberation were tested on real recordings. The other 10 classes, including pitch shift and time stretch, were validated on generated data only.
  - Licence MIT. It is cited as software (Zenodo DOI 10.5281/zenodo.24352878), with no paper.
  - VERIFIED (GitHub README read), [AADD repository](https://github.com/gertelrina/aadd)
- **Synthetic-only training, tested on real dysfluent speech (YOLO-Stutter, Interspeech 2024).**
  - The detector was trained on VCTK-Stutter or VCTK-TTS (90/10 split) and tested only on real Primary Progressive Aphasia speech (38 participants).
  - VCTK-Stutter is waveform editing at WhisperX word alignments. VCTK-TTS injects dysfluencies in the text and synthesises them with VITS, with labels from the VITS duration model.
  - Results on real PPA speech, as average accuracy, best class accuracy and average boundary loss:

    | Training data | Average accuracy | Best class | Boundary loss |
    |---|---|---|---|
    | H-UDM baseline | 41.8% | 70.22% | 52 ms |
    | VCTK-Stutter | 45.71% | 73.08% (repetition) | 46 ms |
    | VCTK-TTS | 54.19% | 92.54% (block) | 21 ms |

  - Naturalness MOS was 4.13 for VCTK-TTS and 2.22 for VCTK-Stutter.
  - The authors say a large gap between simulated and real dysfluency remains.
  - VERIFIED (arXiv HTML, methods and Table 5 read), [Zhou et al. 2024, YOLO-Stutter](https://arxiv.org/html/2408.15297)
- **LLM-Dys (Interspeech 2025).**
  - Size: 12,790 h of synthetic dysfluent speech, 11 types, 109 VCTK speakers.
  - Text and labels are written by an LLM (claude-3-5-sonnet). VITS synthesises the speech, and E2-TTS does word-level insertions because VITS could not produce "um" and "uh".
  - Pauses are planted as silences of 0.8 to 3.5 s at word level and 0.3 to 1.5 s at phoneme level. Prolongations add 0.17 to 0.8 s through the VITS duration matrix.
  - Zero-shot SEP-28k word-level F1: insertion 0.89, repetition 0.68, pause 0.83. These beat the cited baseline (0.77, 0.64, 0.62).
  - The SEP-28k test set is only 200 hand-annotated samples per level.
  - Training also included real fluent VCTK, so it is not purely synthetic.
  - On UCLASS, a frozen Whisper encoder with a head trained on 80 real clips reached F1 0.977 at word level.
  - Naturalness was scored with an automatic aesthetics predictor, not human MOS. The paper does not test whether naturalness predicts real-data performance.
  - VERIFIED (arXiv HTML read in part), [Zhang et al. 2025, LLM-Dys](https://arxiv.org/html/2505.22029v2)
- **Synthetic pronunciation errors for pronunciation training.** Synthetic errors were added to real L2 training data.
  - In the ablation on the Polish GUT Isle corpus, AUC was 0.615 without the synthetic errors and 0.686 with them. Precision at about 40% recall went from 67.22% to 75.25%.
  - Speech-to-speech generated errors (which keep the voice and the durations) reached AUC 0.749. TTS-generated errors reached 0.695. The state-of-the-art baseline was 0.528.
  - On synthetic test errors the AUC was 0.928 to 1.00, far above the real-speech AUC. The authors read this as a synthetic-to-real gap.
  - For lexical stress, a model with attention went from AUC 0.54 to 0.62 with synthetic data. The model without attention did not gain (0.45 to 0.44). The benefit depended on model capacity.
  - VERIFIED (arXiv full text, tables read via the Firecrawl paper index), [Korzekwa et al. 2022, Speech Communication](https://arxiv.org/abs/2207.00774)
- **Voice cloning and paralinguistic signal.**
  - Eight open-source cloning models were tested on five paralinguistic tasks. All 176 model-task configurations stayed above chance, and 161 were significantly worse than real speech. The median drop was 3.2 AUC points.
  - Mean AUC was 0.785 on real speech and 0.736 to 0.768 on cloned speech in "repeat" mode (same words).
  - Emotion and sentiment lost the most signal; accent lost the least.
  - Speaker similarity predicted signal preservation on clean data but not on noisy recordings.
  - Training on English clinical speech cloned into Japanese beat raw cross-lingual transfer for depression and anxiety on real Japanese speech.
  - VERIFIED (arXiv full text read in part), [Synthetic Speech, Real Signal, arXiv 2607.22304](https://arxiv.org/abs/2607.22304)
- **DisSpeech (Mandarin, 2026).**
  - A stutter TTS fine-tuned on 48 h of real stuttered speech (AS-70) made 94 h of synthetic stuttered speech.
  - Adding that to the real data lowered ASR character error on stuttered speech for every model tried. Whisper-large-v3 went from 8.29% to 5.70%, and Qwen3-ASR-0.6B from 6.06% to 4.19%.
  - This is ASR, not cue detection, and the synthesiser was trained on real stutters.
  - Note: the Firecrawl index lists this paper as "Learning from Real Stuttering: Synthetic Mandarin Stuttering Speech for Data Augmentation in Speech Recognition", but the full text is titled DisSpeech (arXiv 2606.21457).
  - VERIFIED (full text read in part), [Lu, DisSpeech, arXiv 2606.21457](https://arxiv.org/abs/2606.21457)
- **Turn-end detection.** Mixing synthetic pauses that match real duration statistics with real data improved results on real test data.
  - UNVERIFIED (search summary only), [arXiv 2503.23439](https://arxiv.org/pdf/2503.23439)

### Inferences
- The pattern across all the tasks found is the same. Synthetic data with exact labels teaches a frame model where a cue is. Real-data accuracy is much lower than synthetic-data accuracy, and a small amount of real labelled data closes much of the gap. This supports step 1 of the plan (a cue model) as a cue locator, provided it is reported with a real-speech check of each cue.
- TTS or speech-to-speech generation transferred better than editing the waveform in both comparisons found (YOLO-Stutter; Korzekwa S2S beating P2P and T2S). Neither was a fully controlled test. So for planted pauses and pitch rises, edits made inside a synthesiser (duration or F0 control in VITS-style models) are likely safer than cut-and-paste. This is an inference.
- AADD's own evidence only shows real-world transfer for noise and reverberation. Its pitch-shift and time-stretch heads have no real-data test. That is the exact gap a lie-cue model would inherit.

### Gaps
- No study was found that pre-trains on synthetic prosodic cues and then fine-tunes on a small real paralinguistic set, with a "no pre-training" control. Most studies mix synthetic data into training.
- No measured transfer for planted F0 rises or planted onset delays on real speech was found.

---

## Q2. How were LibriStutter, synthetic disfluency corpora and filler-insertion corpora built, and how did models trained on them do on real data?

### Takeaway
LibriStutter is rule-based waveform editing of LibriSpeech, with word-level timestamps. Its paper never tested on real stuttering, and later work says its audio quality is low. TTS-built corpora (VCTK-TTS, LLM-Dys) did better on real speech, but still well below their synthetic scores. No filler-insertion corpus with a real-speech test was found. PodcastFillers is real, hand-labelled data (covered in the earlier note).

### Cited Findings
- **How LibriStutter was built.**
  - About 20 h from LibriSpeech train-clean-100, 50 speakers (23 male, 27 female).
  - 15,000 disfluencies, 3,000 of each of five types: sound, word and phrase repetitions, prolongations, and interjections. Revisions were left out.
  - Word times come from Google Cloud Speech-to-Text. Each 4 s window gets either one random disfluency or none.
  - Repetitions copy part or all of a word, with 100 to 350 ms random pauses.
  - Prolongations stretch the last 20% of a word by a factor of 5, with a pitch shift to match the average pitch.
  - Interjections are "umm" sounds cut from real UCLASS recordings and pitch-normalised.
  - Joins are smoothed by interpolation. Labels are CSV files with each word's start, end and type.
  - VERIFIED (ar5iv full text, sections 3 and 5 read), [Kourkounakis et al., FluentNet / LibriStutter](https://ar5iv.arxiv.org/html/2009.11394)
- **FluentNet results.**
  - LibriStutter, 10-fold CV: 86.70% average accuracy. Interjections were the weakest class at 70.12%.
  - UCLASS (real), leave-one-subject-out: 91.75%.
  - The two datasets were trained and tested separately. No cross-corpus (synthetic to real) test is reported. The authors only say LibriStutter is meant to be transferred to real data in future.
  - VERIFIED (same source, Table IV read)
- **Later criticism of LibriStutter.** Later work says direct time- or spectrogram-domain injection, as in LibriStutter, "has been shown to produce low audio quality".
  - VERIFIED (LLM-Dys related work read), [Zhang et al. 2025](https://arxiv.org/html/2505.22029v2)
  - One later paper reports that its LibriStutter copy had no interjection samples.
  - UNVERIFIED (search summary), [arXiv 2302.11343](https://arxiv.org/pdf/2302.11343)
- **VCTK-Stutter, VCTK-TTS and LLM-Dys.** See Q1 for how they were built and how they did on real speech.
  - VERIFIED, [YOLO-Stutter](https://arxiv.org/html/2408.15297); [LLM-Dys](https://arxiv.org/html/2505.22029v2)
- **Filler insertion.**
  - LLM-Dys needed a second TTS (E2-TTS) because VITS could not synthesise "um" and "uh". VERIFIED, [LLM-Dys](https://arxiv.org/html/2505.22029v2)
  - Earlier speech-synthesis work found that synthetic fillers are often unconvincing. UNVERIFIED (search summary), [Dall et al., SSW 2016](https://www.cstr.ed.ac.uk/downloads/publications/2016/Dall_Tomalin_Wester_SSW2016.pdf)
- **PodcastFillers.** It is a real, hand-labelled filler set (145 h, 35K fillers). It is described in the earlier note `ayl-acoustics.md` §2.4 and not repeated here.

### Inferences
- A planted "um" is the cue most at risk of artefact learning. Cut-in fillers (LibriStutter's method) bring a different voice, room and level into the clip. Interjections were also the weakest LibriStutter class. Prefer a TTS or voice-conversion route that can produce fillers in the same voice, or real fillers taken from the same speaker.
- Reporting the synthetic-test score next to the real-test score, as YOLO-Stutter and Korzekwa do, is the accepted way to show the gap.

### Gaps
- No filled-pause detector trained only on synthetic "um" and "uh" and tested on real conversational speech was found (searched: "filled pause detection trained on synthetic inserted um uh TTS tested on real").
- No synthetic corpus for planted response delays (time before the answer starts) was found.

---

## Q3. What do perception studies with manipulated or synthetic speech show about which cues listeners use to judge lying?

### Takeaway
Listeners agree well with each other on what "lying" sounds like:
- rising pitch at the end,
- less loudness at syllable onsets,
- slower speech,
- filled pauses.

These are also the cues of uncertainty. But studies of real lies find that these cues do not track actual lying, and some appear more in truthful speech. So planted cues teach a model the listener's stereotype of lying, not lying itself.

### Cited Findings
- **Goupil, Ponsot, Richardson, Reyes and Aucouturier 2021, Nature Communications 12:861.**
  - Method: reverse correlation. Ten French two-syllable pseudo-words from one male and one female speaker had their pitch flattened and their loudness and duration normalised (480 ms). The CLEESE toolbox then randomly varied pitch, loudness and duration.
  - Study 1: 20 French listeners (one excluded) each judged 880 pairs per session, with 10% repeated, in two sessions. The tasks were which voice sounds more confident and which seems to be lying.
  - Result: voices were heard as "unreliable (i.e., doubtful or lying)" when they had rising intonation, less intensity at the start of each syllable, and a slower speech rate.
  - Honesty and certainty judgments used the same signature, and agreement across the two tasks was 61.4% (SD 9).
  - Listeners from other languages rated the archetypes similarly. Listeners' stated beliefs about lying prosody largely did not match what they actually used.
  - Study 4 (40 listeners): words spoken with "unreliable" prosody were remembered better (d' 1.80 vs 1.68, t(39) = −2.7, p = 0.01, d = 0.26).
  - The study tested perception only, not how real liars speak.
  - VERIFIED (nature.com full text via Firecrawl: results, methods, discussion read), [Goupil et al. 2021](https://www.nature.com/articles/s41467-020-20649-4)
- **Loy, Rohde and Corley 2017, Cognitive Science 41, 1434–1456, "Effects of disfluency in online interpretation of deception".**
  - Two visual-world eye-tracking experiments. A speaker named one of two pictures as the treasure location, fluently or with a filled pause.
  - Disfluent statements were more often taken as lies: listeners clicked the picture that was not named. This held for pauses at the start (Experiment 1) and in the middle (Experiment 2).
  - Eye movements leaned toward the unnamed picture soon after the target word.
  - UNVERIFIED (secondary: summary in an Edinburgh PhD thesis, read in part; the original was not read), [Edinburgh thesis PDF](https://era.ed.ac.uk/server/api/core/bitstreams/31c228c3-c42a-4ebd-a5b6-6d292b12fae4/content)
- **King, Loy, Rohde and Corley (2018 and 2020).** The lie reading of a filler was delayed when the filler had another explanation, such as a car horn.
  - UNVERIFIED (same thesis, secondary), [Edinburgh thesis PDF](https://era.ed.ac.uk/server/api/core/bitstreams/31c228c3-c42a-4ebd-a5b6-6d292b12fae4/content)
- **Loy, Rohde and Corley 2018, Journal of Cognition 1(1):42, "Cues to lying may be deceptive".**
  - An interactive two-player game: 24 pairs, more than 1,100 utterances coded for 19 possible cues.
  - The common "lying cues" were more likely when the speaker told the truth.
  - UNVERIFIED (search summary and a university press summary; the paper was not read), [Edinburgh news](https://www.ed.ac.uk/ppls/news/clues-that-suggest-lying-may-be-deceptive)
- **Kirkland, Lameris, Székely and Gustafson, Interspeech 2022.**
  - A Tacotron 2 spontaneous-speech TTS with prosody control was used. Each of 8 utterances was synthesised with crossed filler position (none, initial, medial), f0 (low, medium, high) and speech rate.
  - 35 Prolific listeners rated each item from very hesitant to very confident.
  - All three effects were additive. Most confident: no filler, low f0, fast rate. Least confident: a medial filled pause, high f0, slow rate. The filled pause had the strongest effect.
  - The paper rated confidence, not lying.
  - The authors note that manipulating recorded speech "often" sounds so unnatural that it biases listeners. This is their reason for using TTS.
  - VERIFIED (PDF text read: abstract, method, results), [Kirkland et al. 2022](https://www.speech.kth.se/stance/papers/kirkland22_interspeech.pdf)
- **Gálvez, Beňuš, Gravano and Trnka, Interspeech 2017.**
  - Listeners judged synthesised true and false statements spoken with varied prosody.
  - Prosody sped up or slowed down their truth judgments (measured as response time).
  - The effect was stronger when the statement's prosody was measured relative to the listener's own voice.
  - UNVERIFIED (abstract page only; synthesiser and sample size not read), [ISCA archive](https://www.isca-archive.org/interspeech_2017/galvez17_interspeech.html)
  - A later paper cites its finding that high intensity in synthesised speech lowered the chance of a "true" judgment. VERIFIED (citing text in Levitan et al. 2018 read)
- **Levitan, Maredia and Hirschberg, Interspeech 2018** (natural speech, Columbia X-Cultural Deception corpus, 340 subjects).
  - Answers that interviewers believed had a faster speaking rate.
  - Speaking rate did not differ between truthful and deceptive answers overall. It differed only in native Mandarin speakers.
  - The authors conclude that interviewers "were exploiting features that were not in fact useful in identifying deception".
  - The best acoustic-prosodic classifier reached F1 72.77.
  - VERIFIED (PDF text read: sections 1–5), [Levitan et al. 2018](https://www.cs.columbia.edu/speech/cxd/Papers/interspeech18.pdf)
- **Other secondary claims.**
  - Fox Tree 2002: disfluent speakers are rated as less honest.
  - Arciuli et al. 2010: people name filled pauses as a sign of lying.
  - UNVERIFIED (quoted in the Edinburgh thesis; not read)
  - Pistono, De Keersmaecker and Hartsuiker (CogSci 2024), "Deceptive deception: disfluencies are incorrectly interpreted as cues to deceptive speech". UNVERIFIED (title from a search result only)
- **Trustworthiness of voices.** An Essex PhD thesis reports that pitch, speech rate and other acoustic features shape trust judgments for both human and synthesised voices.
  - UNVERIFIED (search summary), [Maltezou-Papastylianou thesis](https://repository.essex.ac.uk/41758/1/CMaltezou_PhD_Thesis_corrections_without_highlights.pdf)

### Inferences
- The perception studies give a well-defined, testable set of "perceived-lie" cues: rising final pitch, lower onset intensity, slower rate, and medial filled pauses. These are good targets for a planted-cue model because their direction is known.
- The production studies (Levitan 2018; Loy 2018, unverified) warn that these cues do not reliably mark real lies. A model trained on planted cues therefore learns "sounds like lying to a listener". If a paper claims more than that, a real-deception test is needed. Report the two separately: cue detection accuracy and lie detection accuracy.
- Goupil et al. flattened and normalised the base recordings before perturbing them. That is a useful control design for planting cues: every clip, including the "no cue" clips, goes through the same processing.

### Gaps
- No study was found that used TTS voices with varied hesitation and asked listeners about lying, as opposed to confidence or truth of facts. Kirkland 2022 is the nearest, and it rated confidence.
- The Loy 2017 and 2018 primary papers were not read in this session (PMC was blocked).

---

## Q4. Is there work that pre-trains on planted cues and then tests on real deception?

### Takeaway
None was found. This appears to be an open gap and a possible contribution. It is not proof that no such work exists.

### Cited Findings
- Searches run, with no matching paper:
  - built-in web search, "deception detection speech pretraining synthetic data augmentation pauses pitch transfer real lies" (extended mode);
  - Firecrawl paper index, "pre-training on synthetic speech prosody or disfluency transfers to real paralinguistic task" (40 results, none about deception).
- The nearest results were deepfake-voice detection and a turn-taking model with synthetic pauses.
- VERIFIED (search results inspected), [search result example, arXiv 2503.23439](https://arxiv.org/pdf/2503.23439)

### Inferences
- A paper could frame planted-cue pre-training followed by a real deception test as a new experiment. The closest evidence suggests it will transfer weakly: the synthetic-to-real gaps in Q1, and the perceived-versus-real cue mismatch in Q3. A null result on the real test is a reportable and expected outcome.

### Gaps
- DOLOS, the Columbia corpora and the court-trial set were not searched for synthetic augmentation baselines in this session.

---

## Q5. Known risks: models learning editing artefacts instead of the cue, and how studies controlled for it. What anti-spoofing work teaches.

### Takeaway
This risk is well documented. Detectors trained on spliced audio learn the splice. Detectors trained on deepfake corpora learn silence, duration and loudness. Spectrogram-based models were hurt the most in the main splice study. The documented fixes:
- splice inside silence with overlap-add,
- run every clip, including negatives, through the same processing,
- check on real speech, filtered speech and other datasets.

### Cited Findings
- **Splicing artefacts in partially faked speech (Negroni et al. 2024).**
  - The authors separate "intrinsic" artefacts (differences between the joined segments) from "induced" ones (windowing and discontinuities from the splicing itself).
  - A detector with no training, which only thresholds the spectral dynamic range, reached EER 6.16% on PartialSpoof and 7.36% on HAD.
  - They trained four detectors on PartialSpoof and tested them on a high-pass-filtered copy with the artefacts removed:
    - RawNet2 and LCNN were almost unaffected;
    - SENet34 went from 22% to 27.2% EER;
    - MCG-Res2Net50 (CQT input) went from 0.6% to 43.2%, close to chance.
  - Mitigations they report:
    - splice inside the longest silence (found with a VAD);
    - overlap-add with windows of at least 1024 samples plus low-frequency noise (the most effective of those tried);
    - apply the same filtering to training and test data;
    - use source audio rich across all frequencies.
  - VERIFIED (arXiv HTML read in part), [Negroni et al. 2024](https://arxiv.org/html/2408.13784v1)
- **Shortcut audit of audio deepfake data (Müller, Kawa et al. 2026).**
  - 20 corpora (2.9M files) were checked. Duration, silence, loudness and spoken content were each strongly linked to the real/fake label.
  - Trimming real test clips raised false positives in academic detectors. A commercial detector's false positives on real CommonVoice speech went from 2.1% to 20.1% when clips were cut from 4 s to 1 s.
  - Duration normalisation did not remove the effect.
  - VERIFIED (arXiv abstract page only), [Right for the Wrong Reasons, arXiv 2612.07089](https://arxiv.org/abs/2612.07089)
- **Silence shortcuts.**
  - In ASVspoof 2019 LA, leading silence alone classifies fakes at about 85% accuracy.
  - In audio-visual deepfake sets, a simple silence classifier exceeds 98%.
  - UNVERIFIED (search summaries), [Smeu et al., arXiv 2412.00175](https://arxiv.org/html/2412.00175v3); [arXiv 2611.32457](https://arxiv.org/pdf/2611.32457)
- **Waveform editing versus TTS for planted cues.** Waveform editing scored MOS 2.22 against 4.13 for TTS, and it transferred worse to real aphasia speech. VERIFIED, [YOLO-Stutter](https://arxiv.org/html/2408.15297)
- **Artificial manipulation can bias listeners.** Kirkland et al. say manipulated recordings often sound unnatural enough to bias listeners, which is why they used TTS. VERIFIED, [Kirkland et al. 2022](https://www.speech.kth.se/stance/papers/kirkland22_interspeech.pdf)
- **LibriStutter's own edits.** LibriStutter pitch-shifts its prolongations and interjections and interpolates its joins. It did not test whether models detect these edits. VERIFIED, [FluentNet](https://ar5iv.arxiv.org/html/2009.11394)
- **Whisper as an encoder for synthetic-speech detection.**
  - Adding Whisper encoder features to existing front-ends cut deepfake EER by 21% on In-the-Wild, a set not used in training. Training was on ASVspoof 2021 DF.
  - UNVERIFIED (search summary of the abstract), [Kawa et al., Interspeech 2023](https://arxiv.org/abs/2306.01428)
- **Where Whisper keeps prosody: the evidence conflicts.**
  - One 2026 study says speaking style is strongly encoded in the top third of the encoder.
  - WHISTRESS says deeper encoder and decoder layers hold less pitch, energy and duration information.
  - A codec paper says Whisper's pitch probe falls from layer 6 onward (0.78 to 0.58).
  - UNVERIFIED (search summaries only), [arXiv 2609.00727](https://huggingface.co/papers/2609.00727.md); [WHISTRESS, arXiv 2505.19103](https://arxiv.org/pdf/2505.19103); [arXiv 2510.20504](https://arxiv.org/pdf/2510.20504)
- **Wagner TTS control** (prosody-free TTS used to test whether a model reads words rather than voice). Already in `ayl-acoustics.md` §6, not repeated.

### Inferences
- Controls to build into the planted-cue experiment. Each follows from the findings above; none was tested here.
  1. **Null edits.** Pass every negative clip through the same pipeline with the cue set to zero: the same time-stretch or vocoder at factor 1.0, and the same pitch shifter at 0 cents. The splice study shows matched processing removes much of the shortcut.
  2. **Splice only in silence, with overlap-add,** for inserted pauses and fillers.
  3. **Where possible, plant pitch and duration cues inside a TTS or voice-conversion model** rather than editing afterwards.
  4. **Artefact probe.** Train a classifier to tell "edited, cue zero" from "edited, cue present" using only spectral features above 4 kHz or under 60 Hz. If it succeeds, the cue model may be reading artefacts.
  5. **High-pass and low-pass test copies,** as Negroni et al. did, to see whether frame scores survive.
  6. **Duration and silence checks.** Make sure planted-pause clips are not simply longer or quieter overall. Trim or pad all clips to fixed windows, since AADD already uses 8 s windows.
  7. **The real-recording check AADD itself lacks for pitch and time classes.** Record or collect a small set of real speech with naturally produced, hand-labelled pauses and rising pitch, and report the drop.
- Whisper-small is a reasonable encoder for prosody and timing cues, given its use in AADD and in LLM-Dys. Because the layer evidence conflicts, keep AADD's learned weighted sum over all layers rather than picking one layer, and report the learned layer weights.

### Gaps
- No study was found that measured artefact learning for planted pitch rises, as opposed to splices, in a paralinguistic model.
- The Whisper prosody probing papers were not read at the primary source.
- How AADD weights its degradation classes, its loss and its augmentation order are not documented in the README.
