# Measurement layer research: voice and timing cues for a within-speaker, per-word analysis library

Research date: 2026-12-27. Research only. No code, no installs, no git.
Method: built-in WebSearch, WebFetch of licence files and dataset pages, Europe PMC abstracts, and the Firecrawl paper index (full-text passages where licensed). All queries were generic.

Reading marks used below:
- "read in full" means the whole document was read.
- "read in part (X)" means only the named parts were read.
- "abstract only" means only the abstract or a database summary was read.
- "UNVERIFIED" means I did not check it against a primary source in this session.

Licence wording quoted below comes from the live licence file or model card fetched on 2026-12-27. This is a technical reading, not legal advice.

---

## 0. Short answer

- Only a small set of measures stays trustworthy on ordinary phone or laptop audio: F0 (level, range, variability), word and pause timing, and loudness change within one session. Jitter, shimmer, HNR, CPP, H1-H2, alpha ratio and spectral tilt move with the microphone, the room, AGC and lossy codecs. They are only usable for comparisons within one device and one session, in quiet rooms, from lossless files.
- Measure from the original file at its native sample rate, not from Whisper's 16 kHz copy. Perturbation measures need more than 19 kHz to be "acceptable" and more than 26 kHz to be "recommended" (Deliyski et al. 2005b).
- Whisper word times run about 150 ms early on average (FA-Bench 2026). Whisper also tends to drop "um" and "uh". Both distort per-word windows and pause measures. Re-align words with MFA, or at least correct for the offset, and detect fillers separately.
- Per-speaker normalisation is the best-supported normalisation for paralinguistic tasks. In the largest cross-corpus comparison I read, speaker normalisation came closest to the best result: distance to maximum UAR was 0.36, against 0.98 with no normalisation and 0.82 with corpus normalisation (Schuller et al. 2015).
- Licence status. These can be dependencies or be bundled with an MIT library: Silero VAD (MIT), WebRTC VAD (MIT wrapper, BSD-style WebRTC code), librosa (ISC), torchaudio (BSD-2), MFA code (MIT), pyannote code (MIT), and HuBERT or wav2vec2 base checkpoints (Apache-2.0). These must stay optional and outside the MIT package: openSMILE (non-commercial research licence), Praat and Parselmouth (GPL-3), MMS weights and the torchaudio MMS_FA bundle (CC-BY-NC 4.0), CrisperWhisper (CC-BY-NC 4.0), and the audEERING emotion model (CC-BY-NC-SA 4.0). pyannote models are gated on Hugging Face. WavLM weights have an unclear licence.
- I found no cognitive-load speech set that downloads with no sign-in, request or agreement. Open emotion or arousal sets are RAVDESS (CC BY-NC-SA 4.0), CREMA-D (ODbL), TESS (CC BY-NC 4.0) and EmoDB 2.0 (CC0, per audEERING's page). One naturalistic workplace-stress set with raw audio, WorkStress3D, is CC BY 4.0 on Mendeley Data.

---

## 1. Feature definitions and the recording conditions they need

### 1.1 What eGeMAPS contains

Source: Eyben et al. 2016, "The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective Computing", IEEE Trans. Affective Computing 7(2):190-202, doi 10.1109/TAFFC.2015.2457417. I could not open the paper itself because the open copies timed out or failed DNS. So the facts below come from the openSMILE configuration files, which are the reference implementation, and from secondary papers.

Feature families (category table in Dixit et al. 2024, arXiv 2409.09511, read in part, Table I):
- Energy or amplitude: loudness, equivalent sound level, HNR, shimmer.
- Frequency: F0, jitter, F1 to F3 frequency and bandwidth.
- Spectral balance: alpha ratio, Hammarberg index, spectral slope, MFCC 1 to 4, H1-H2, H1-A3, spectral flux.
- Temporal: rate of loudness peaks, mean and SD of voiced and unvoiced segment lengths, and a syllable-rate proxy.

Counts: 25 low-level descriptors and 88 functionals for eGeMAPS. This is from secondary search snippets, so the counts are UNVERIFIED against the paper. The GeMAPS split of 18 descriptors plus 7 extra was garbled in one source and is also UNVERIFIED.

Implementation parameters from the openSMILE GeMAPS v01b core configuration (`config/gemaps/v01b/GeMAPSv01b_core.lld.conf.inc`, read in full through the fetch tool) and the eGeMAPS v02 configuration (`config/egemaps/v02/eGeMAPSv02_core.lld.conf.inc`, read in full):
- Framing: frameStep 0.010 s. The short frame is frameSize 0.020 s Hamming, although the instance is named "25". The long frame is 0.060 s Gaussian (sigma 0.4).
- F0: subharmonic summation (SHS), minPitch 55 Hz, maxPitch 1000 Hz, voicingCutoff 0.70, nHarmonics 15. The output is named `F0semitoneFrom27.5Hz`, so F0 is given in semitones relative to 27.5 Hz.
- Jitter and shimmer: cPitchJitter with jitterLocal = 1 and shimmerLocalDB = 1, minNumPeriods = 2, minCC = 0.5.
- HNR: autocorrelation-based HNR in dB (`HarmonicsToNoiseRatioACFLogdB`).
- Formants: LPC order p = 11 on audio resampled to 11 kHz (targetFs = 11000), 5 formants tracked between 50 and 5450 Hz, bandwidths saved.
- Harmonic differences: H1-H2 and H1-A3 (log), formant amplitudes 1 to 3.
- Spectral: spectral slope over 0-500 Hz and 500-1500 Hz, alpha ratio and Hammarberg index enabled, spectral range 0-5000 Hz, spectral flux.
- MFCC: 26 mel bands from 20 to 8000 Hz, MFCC 1 to 4, cepLifter 22.
- Loudness: auditory spectrum (PLP-style, compression 0.33) summed over 26 mel bands between 20 and 8000 Hz.
- Band edges for alpha ratio (commonly 50-1000 Hz over 1-5 kHz) and Hammarberg index (commonly 0-2 kHz peak over 2-5 kHz peak) are not stated in the config I read. UNVERIFIED.

What this means for the design (my inference from the parameters above):
- The mel and MFCC path runs up to 8 kHz and spectral measures up to 5 kHz. Audio sampled at 8 kHz (narrowband telephone) therefore cannot give valid alpha ratio, Hammarberg index, MFCC or loudness values.
- A 60 ms F0 window and a 55 Hz floor mean a 100 ms patch holds about 5 to 20 glottal periods for adult voices. That is enough for F0. It is thin for jitter and shimmer, because cycle-to-cycle statistics need many periods. So per-word jitter on a 150 ms word is noisy by construction.
- eGeMAPS functionals were designed for utterance-level summaries. Per-word use is a departure from the published set and should be labelled as such.

### 1.2 Cepstral peak prominence (CPP and smoothed CPPS)

- CPP is the height of the cepstral peak above a regression line through the cepstrum. CPPS smooths it over time and quefrency. It is a periodicity or breathiness measure that works on connected speech as well as vowels.
- Values depend heavily on the implementation. For the same pulse trains, Hillenbrand's software gave CPP 35.0 ± 3.8 dB and KayPENTAX gave 20.5 ± 2.7 dB (Skowronski et al. 2015, J Voice, PMID 25944288, abstract only). Never compare CPP across tools or settings. Fix one implementation and record its parameters.
- Heller Murray et al. 2022 give a guide to computing CPP in Praat and list external factors that change CPP (J Voice, PMID 36210224, abstract only).

### 1.3 Recording conditions per family, with evidence

| Family | Sample rate | Noise and SNR | Microphone and distance | Lossy codecs, VoIP, phone | Valid on ordinary phone or laptop? |
|---|---|---|---|---|---|
| F0 (mean, range, SD) | Any wideband rate is fine. Perturbation-grade work wants more than 19 kHz (below) | Most noise-resistant measure (Carson et al. 2003, abstract only) | Robust across devices (Fahed et al. 2025, Zhang et al. 2021 and 2024, Dagtan 2026, Noffs et al. 2023) | Robust to MP3 down to 32 kbps (Cavalcanti et al. 2021). Least affected by videoconferencing (Weerathunge et al. 2021). Autocorrelation F0 is robust, but F0 taken from the CPP peak is not (Awan et al. 2025 Frontiers) | Yes |
| Jitter (local) | Recommended over 26 kHz, acceptable over 19 kHz, critical at 12 kHz (Deliyski et al. 2005b) | Recommended SNR over 42 dB, acceptable over 30 dB, unacceptable below 30 dB (Deliyski et al. 2005a) | Mixed. Good agreement on Android (Fahed 2025). Unacceptable random error across smartphones (Jannetts et al. 2019). Among the most robust to room and microphone (Bottalico et al. 2020) | Raised by G.729 VoIP, MP3 and WMA, but not by FLAC (Zhu et al. 2010). Resistant to MP3 in Cavalcanti 2021. Changed by Opus (Tran et al. 2022) | Only within one device and session, high SNR, lossless |
| Shimmer | Same as jitter | Same as jitter | Biased on mobile devices (Fahed 2025). Unacceptable random error (Jannetts 2019) | Raised by VoIP and MP3 (Zhu 2010). Sensitive to MP3 compression (Cavalcanti 2021). Degraded by narrowband Opus (Tran et al. 2026) | Within-session only, and weak |
| HNR | Same as jitter | Noise lowers HNR directly | Biased on mobile devices (Fahed 2025). iPhone HNR 2.20 dB higher than clinical system (meta-analysis, Barsties v. Latoszek et al. 2025) | Affected by microphone and MP3 (Cavalcanti 2021). Degraded by narrowband Opus (Tran 2026) | Within-session only |
| CPP or CPPS | No firm threshold found | Sensitive to noise (Awan et al. 2025 Frontiers, Bottalico 2020) | Significant bias but acceptable random error on smartphones (Jannetts 2019). Weak device effect, small-to-moderate distance effect, strong room effect (Awan et al. 2025 J Voice). Correlation with reference over 0.90 | Affected by microphone and MP3 (Cavalcanti 2021). Changed by Opus (Tran 2022) | Within-device relative change only |
| Formants F1 to F3 | At least 11 kHz for the openSMILE LPC path | Not quantified | F1, F2 and F4 showed device effects (Dagtan 2026). Lossless phone apps are better than Zoom (Zhang et al. 2021). Non-linear differences across methods (Zhang et al. 2024) | F2 resistant to MP3 (Cavalcanti 2021). Vowel space changed by Opus (Tran 2022) | F1 and F2 with caution |
| Spectral tilt (L/H ratio, spectral slope, alpha ratio, Hammarberg, H1-H2) | At least 10 to 16 kHz (bands reach 5 to 8 kHz) | L/H ratio not affected by background noise but affected by recording method (Awan et al. 2025 Frontiers) | Strong device effect on L/H ratio (Awan et al. 2025 J Voice). Consumer microphones shift centre of gravity by at least +175 Hz (Noffs 2023) | H1-H2 affected by MP3 (Cavalcanti 2021). Narrowband removes bands above 3.4 kHz | No, except within one device |
| Loudness or intensity | Any | Noise raises the floor | Changes with distance and gain. Zoom showed "unexpected drops in intensity" (Zhang 2021). Microphone gain can be mistaken for emotional energy (Busso et al. 2013, introduction) | AGC and noise suppression change it (inference from the Zoom findings) | Only as change relative to the speaker's own session baseline |
| Timing (word, pause, rate) | Any | VAD errors grow with noise | Pause length and pause variability agreed poorly between reference and plug-and-play microphones (Noffs 2023) | Zoom showed linear temporal drift over long sessions (Zhang 2024) | Word and rate yes. Pauses with care |

Smartphone and ambient-noise evidence:
- With synthesised deviant vowels, ambient noise up to 50 dBA was acceptable for smartphones. Some phones apply signal processing that changes jitter and NHR estimates once formant movement is added, so the authors limit voice material to a sustained /a/ (Lebacq et al. 2017, J Voice 31(5):550-556, abstract only).
- Many recording methods, including a smartphone with a low-cost headset, correlate above 0.90 with a research microphone. The authors recommend a smartphone with a low-cost headset microphone (Awan et al. 2024, JSLHR, PMID 38749007, abstract only).
- For sentences, CPP was sensitive to microphone type, noise and sentence type. Autocorrelation F0 correlated strongly across methods. L/H ratio changed with recording condition but not with background noise (Awan et al. 2025, Front. Digit. Health, PMC12283706, abstract only).
- Room acoustics may matter more than microphone quality. Jitter and CPPS were the most robust to room and microphone, followed by shimmer, AVQI, HNR, pitch strength and spectral tilt (Bottalico et al. 2020, J Voice, abstract only).
- A meta-analysis of 10 studies (379 participants) compared iPhone recordings with a clinical system. HNR was higher by 2.20 (95% CI 0.59 to 3.82) and AVQI lower by 0.53. Apple and Samsung differed in jitter and CPPS (Barsties v. Latoszek et al. 2025, AJSLP, PMID 41037430, abstract only).
- Remote calls change behaviour as well as the channel. Children's F0, intensity and CPPS were all higher in remote sessions than in person (Kondaurova et al. 2026, JASA, abstract only). Tracy et al. 2020 (JSLHR, title and abstract stub only) studied the same effect in adults. UNVERIFIED in detail.

Lossy compression:
- MP3 at 128, 64 and 32 kbps: f0, F2 and jitter% resisted. HNR, H1-H2 and CPP were affected by both microphone and compression. Shimmer% was sensitive to compression only (Cavalcanti et al. 2021, J Voice 37(2):162-172, abstract only).
- Simulated G.729 VoIP increased jitter% and shimmer%. MP3 and WMA also increased them. FLAC did not (Zhu et al. 2010, Folia Phoniatr Logop 62(6):288-296, abstract only).
- Six videoconferencing platforms changed every measure except mean f0. Microsoft Teams had the smallest effect and Zoom with enhancements the largest (Weerathunge et al. 2021, JSLHR 64(7):2586-2599, abstract only).
- Opus at three bit rates changed CPP, voice breaks, jitter, vowel space area and pitch (Tran et al. 2022, Interspeech, abstract only). Narrowband Opus degraded HNR and shimmer (Tran et al. 2026, JSLHR, abstract only).
- Compression effects were feature-specific and depended on the converter tool. Voice features were more stable than MFCCs (Oreskovic et al. 2024, JMIR, PMC11058552, abstract only).
- Narrowband telephony carries about 300-3400 Hz at 8 kHz sampling. Wideband carries 50-7000 Hz at 16 kHz. AMR-WB carries 50-6400 Hz, with 6400-7000 Hz only in its top mode (Wikipedia pages on wideband audio and AMR-WB, search snippets only, UNVERIFIED against ITU texts).

### 1.4 Which measures stay valid on ordinary phone or laptop recordings

From the evidence above, assuming a lossless file in a quiet room:
1. Valid across devices: F0 level, range and variability (in semitones, relative to the speaker), word durations, speech rate and articulation rate.
2. Valid as within-session change only: loudness, CPPS, F1 and F2, spectral slope, voiced and unvoiced segment lengths, and pause durations (with the caveats in Section 2).
3. Valid only for high-SNR, lossless, fixed-microphone recordings, and then only within the session: jitter, shimmer, HNR, H1-H2, H1-A3, alpha ratio, Hammarberg index.
4. Not valid after narrowband phone or VoIP codecs: everything in group 3, plus any band above 3.4 kHz.

---

## 2. Timing measures

### 2.1 Voice activity, pauses and response latency

Silero VAD quality, from the maintainers' own wiki (github.com/snakers4/silero-vad/wiki/Quality-Metrics, read in full, maintainer-reported and not independently reproduced). ROC-AUC on 31.25 ms segments:

| Dataset | WebRTC | Silero v5 | Silero v6 |
|---|---|---|---|
| Multi-Domain Validation | 0.73 | 0.96 | 0.97 |
| MSDWild (noisy) | 0.62 | 0.79 | 0.79 |
| VoxConverse test | 0.65 | 0.94 | 0.94 |
| AISHELL-4 test | 0.74 | 0.94 | 0.94 |

On noise-only audio (ESC-50), the share correctly judged as non-speech was 0 for WebRTC and 0.87 for Silero v6. This is maintainer-reported.

Independent check (arXiv 2601.17270, read in part: results and limitations): maximum MCC was 0.72 for Silero and 0.41 for WebRTC (0.47 with hysteresis), on a small 1.1-hour dataset. Larger windows lowered ROC-AUC.

No current head-to-head between pyannote and Silero was found. A 2021 comparison against an older Silero release is reported second-hand only. UNVERIFIED.

Pause threshold:
- 250 ms comes from Goldman-Eisler (1968), to separate articulatory pauses from hesitation pauses (de Jong and Bosker 2013, DiSS workshop, seen only as a search snippet).
- de Jong and Bosker recommend 250 to 300 ms, per a secondary slide deck. UNVERIFIED against the paper.

Fragility across microphones: Noffs et al. 2023 (PMC11309067, abstract read in full) found "particularly" poor agreement for fine timing metrics, including mean pause length and pause length variability, between plug-and-play and reference microphones. Pause measures therefore depend on the channel, through VAD sensitivity to noise and level.

Response latency means the gap from the end of the other person's turn to the start of the speaker's answer. No study in this session measured its automatic accuracy directly. My inference: its error is the sum of the two VAD boundary errors, plus diarization errors when both voices share one channel. The safest design records one channel per speaker, which gives exact turn boundaries. It should also report latency together with the VAD boundary uncertainty.

### 2.2 Word timing and forced alignment

- Rousso et al. 2024 (arXiv 2406.19363, read in part: Tables 1 to 3, methods). Word-boundary accuracy on TIMIT:

  | Aligner | within 10 ms | within 25 ms | within 50 ms | within 100 ms |
  |---|---|---|---|---|
  | MFA | 41.6% | 72.8% | 89.4% | 97.4% |
  | WhisperX | 22.4% | 52.7% | 82.4% | 94.2% |
  | MMS | 18.6% | 43.5% | 75.7% | 94.7% |

  MFA came out ahead on conversational Buckeye as well.
- FA-Bench 2026 (arXiv 2609.32396, read in part: results and conclusions): "Whisper is about 150 ms early", about equally at both ends of a word, so "its word durations are right to within 16 ms". Seven of eight commercial APIs start words late. Systems that report on an 80 ms grid are capped near F1 0.5 at 20 ms tolerance.
- Zolkepli 2026 (arXiv 2610.17782, abstract only): CTC aligners start words late. MFA scores 36.5 ms word-boundary error on landline calls, against 16.0 ms for a Whisper-LoRA aligner. The model licence was not checked. UNVERIFIED.
- Wagner and Zusag 2026 (arXiv 2610.22583, abstract only): fillers, laughter and disfluencies corrupt word boundaries. Adding filler and event units halves the error next to laughter.

Consequence for the existing tool: it aligns words with Whisper and erases 100 ms patches. A 150 ms systematic shift is larger than one patch. Per-word acoustic windows should come from a re-alignment (MFA, or a CTC aligner with an offset correction), not from raw Whisper timestamps.

### 2.3 Speech rate and articulation rate

- Definitions as used by Bradlow et al. 2017 (PMC5848867, read in part): speech rate is syllables per second of total time. Articulation rate is syllables per second with silent pauses of at least 100 ms and major disfluencies removed.
- de Jong and Wempe 2009 (Behav Res Methods, PMID 19363178, abstract only) made a Praat script that counts intensity peaks flanked by dips and drops unvoiced peaks. Correlations with human counts on Dutch were "high", but the abstract gives no numbers.
- Illner et al. 2022 (JSLHR, PMID 35302874, abstract only) compared eight methods. ASR followed by hyphenation (Google and Pyphen) did best, with r above .87 on monologues and above .91 on reading. The Praat intensity script reached r above .65 and above .78.
- Arzbecker and Tjaden 2026 (JASA, PMID 42268776, abstract only): automated speaking rate correlated with manual rate at r = 0.623 to 0.998. Default settings underestimated both rates. Tuning the dip thresholds cut proportional error by about 60%.
- Iwarsson et al. 2023 (LPV, PMID 34672858, abstract only): against perceived tempo, words per minute correlated r = .91, syllables per second r = .89, and script articulation rate r = .69.

Recommendation (inference): since a transcript already exists, compute rate from aligned words and dictionary syllable counts, not from intensity peaks. Keep the Praat-style peak counter only as a cross-check.

### 2.4 Filled pauses ("um", "uh")

- Zhu, Caceres and Salamon 2022, "Filler Word Detection and Classification: A Dataset and Benchmark" (Interspeech, arXiv 2203.15135, read in part: dataset, pipeline, Table 1). They note that ASR systems "typically do not transcribe non-lexical fillers". Fillers therefore show up as places where VAD is active but ASR outputs nothing. Their pipeline (VAD, then ASR, then a wav2vec classifier) reached segment F1 94.2% and event F1 92.8% on PodcastFillers. The version without ASR reached event F1 71.0%. Gentle reached 70.4%.
- Dataset: PodcastFillers has 145 h, over 350 speakers, and 35K annotated fillers. Its licence is Adobe's non-commercial research licence (search result summary of the Zenodo record). Audio comes from SoundCloud under CC-BY, CC-BY-SA and CC-BY-ND 3.0. UNVERIFIED beyond the search summary.
- Filler-semi-CRF code (github.com/gzhu06/Filler-semi-CRF): MIT, "Copyright (c) 2023 Ge Zhu", LICENSE read. Weights trained on PodcastFillers may inherit the non-commercial terms. UNVERIFIED.
- CrisperWhisper (huggingface.co/nyrahealth/CrisperWhisper, model card read): licence tag "cc-by-nc-4.0". It "Transcribes every spoken word exactly as it is, including and differentiating fillers like 'um' and 'uh'." Segmentation F1 on AMI IHM is 0.79, against 0.63 for Whisper large-v2 and 0.66 for v3. The card says this v1 is superseded by version 2.0.
- "Uhm" (Desert Ant Labs) uses a source-available licence, not open source (search snippet only).

Recommendation (inference): the cheapest open route reuses the existing Whisper output plus Silero VAD. Flag VAD-active, ASR-silent gaps of 150 ms to 2 s as filler candidates, matching the candidate window in Zhu et al. A small classifier trained on openly licensed data can confirm them later. Silent pauses and filled pauses must be counted separately, or pause totals will be inflated wherever Whisper dropped a filler.

---

## 3. Within-speaker normalisation

Methods seen in the literature:
1. Per-speaker z-normalisation of each feature or functional over all of that speaker's speech ("SN").
2. Corpus normalisation ("CN").
3. Speaker then corpus normalisation ("SCN").
4. Iterative feature normalisation (IFN). It iteratively finds each speaker's neutral speech, fits the normalisation on that subset only, then applies the affine transform to all of that speaker's speech (Busso et al. 2013).
5. Adversarial removal of speaker information from SSL representations (Gat et al. 2022).
6. Per-utterance standardisation of SSL features, which removes much speaker information (van Niekerk et al. 2021, arXiv 2108.00917, abstract only).
7. In statistics, a random intercept per participant in mixed models (Kappen et al. 2024).

How much it helps:
- Schuller et al. 2015, "Cross-Corpus Acoustic Emotion Recognition: Variances and Strategies (Extended Abstract)", ACII. Read in full. Six corpora, 1,820 results, distance to the best achievable result (DTM, lower is better):

  | Normalisation | DTM on UAR (mean) | DTM on WAR (mean) |
  |---|---|---|
  | None (NN) | 0.98 | 1.26 |
  | Corpus (CN) | 0.82 | 0.82 |
  | Speaker (SN) | 0.36 | 0.65 |
  | Speaker then corpus (SCN) | 0.40 | 0.65 |

  The authors' summary: "speaker normalization led to the best results". Their SN uses "the whole context of each speaker ... without knowing the emotion contained".
- Busso et al. 2013, IEEE TAC 4(4):386-397. Read in part: abstract and introduction. IFN beats both no normalisation and global normalisation on IEMOCAP and on uncontrolled recordings. The paper's numbers were not read. A search snippet attributes "+9.7% over no normalisation" to the 2011 ICASSP version. UNVERIFIED. The introduction warns that microphone gain differences can make loud speech look emotional unless energy is normalised.
- Gat et al. 2022 (arXiv 2202.01252, read in part: Table 1, Section 4). On IEMOCAP speaker-independent 5-fold, weighted accuracy rose from 71.9% to 74.2% with HuBERT Large, and speaker-dependent rose from 78.3% to 81.0%. A speaker-ID probe on the representation fell from 60.7% to 45.9%.
- Chowdhury 2026 (arXiv 2607.17452, abstract only): "acoustic reliability collapses to near-zero once speaker identity is controlled". Interaction features stay reliable after speaker normalisation. This is a strong warning. Much of what looks like a stable acoustic cue is the speaker's voice, not their state.

Practical points for the library (inference):
- Normalise against a baseline from the same speaker, the same device and the same session. A baseline from another session confounds state with channel.
- Prefer robust statistics (median and MAD) over mean and SD, because baseline segments are short and outliers are common.
- Report both raw values and baseline-relative z-scores, and state how many seconds of baseline were used.
- IFN's idea of fitting on presumed-neutral speech only fits a protocol with a low-stakes warm-up segment.

---

## 4. Open-source tools and their licences

| Tool | Licence (verbatim key lines, fetched 2026-12-27) | Can an MIT library depend on it or bundle it? |
|---|---|---|
| openSMILE (C++) and opensmile-python | "audEERING Research License Agreement". "You may use, copy, reproduce, and distribute this Software for any non-commercial purpose". "You may NOT use or distribute this Software or any derivative works in any form for commercial purposes". Distribution "for use with commercial products (no matter whether free or paid)" counts as commercial | No bundling and no required dependency. At most an optional extra that the user installs, with a clear non-commercial warning |
| Praat | README: "the whole of Praat is distributed under the General Public License, version 3 or later" | Calling a separately installed Praat executable is generally treated as aggregation. Do not vendor it. FSF FAQ not quoted (fetch rate-limited). UNVERIFIED wording |
| Parselmouth | "GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007" | Importing it creates a combined work under the FSF reading. Keep it as an optional extra only, never a hard dependency |
| librosa | ISC. "Copyright (c) 2013--2026, librosa development team". "Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted" | Yes |
| torchaudio | BSD 2-Clause. "Copyright (c) 2017 Facebook Inc. (Soumith Chintala)" | Yes. Note: from 2.9, torchaudio is in a maintenance phase and load/save are aliases to TorchCodec. `forced_align` was marked for removal in 2.9 docs, then kept: "the C++ and CUDA extensions we'd marked for deprecation are staying" (pytorch/audio issue 3902, update of 21 Jan 2026, read in part) |
| torchaudio MMS_FA bundle and MMS weights | Docs: weights "under CC-BY-NC 4.0 License". fairseq MMS README: "The MMS code and model weights are released under the CC-BY-NC 4.0 license." | No for weights. Use `forced_align` with a permissive CTC model instead |
| Silero VAD | "MIT License", "Copyright (c) 2020-present Silero Team" | Yes. Weights ship in the MIT repo |
| WebRTC VAD (py-webrtcvad) | "The MIT License (MIT)", "Copyright (c) 2016 John Wiseman". Bundled WebRTC code: "Copyright (c) 2011, The WebRTC project authors", BSD-style with three conditions | Yes, keeping both notices |
| pyannote.audio | Code "MIT License", "Copyright (c) 2020 CNRS" | Code yes |
| pyannote models | segmentation-3.0: licence tag "mit", but gated: "You need to agree to share your Hugging Face information to access this model." speaker-diarization-community-1: "cc-by-4.0", same gate, for pyannote.audio 4.x | Not suitable as a default. The gate needs a Hugging Face account and acceptance, which conflicts with a no-sign-in design. Whether re-hosting gated files is allowed despite the permissive tag is UNVERIFIED. Keep it as an opt-in |
| Montreal Forced Aligner | MIT, "Copyright (c) 2016 Montreal Corpus Tools". Installed via conda-forge with Kaldi and related packages | Code yes. Kaldi's licence is UNVERIFIED this session. Pretrained "English MFA acoustic model v3.1.0" is "CC BY 4.0", so attribution is required and commercial use is allowed |
| wav2vec2 base (facebook/wav2vec2-base-960h) | "apache-2.0", not gated | Yes, with Apache notices. A usable permissive CTC model for `forced_align` |
| HuBERT base (facebook/hubert-base-ls960) | "apache-2.0", not gated | Yes |
| WavLM (microsoft/wavlm-base-plus) | Card: "The official license can be found here", pointing to the UniSpeech LICENSE, which is "Attribution-ShareAlike 3.0 Unported" (CC BY-SA 3.0). The unilm repo LICENSE is "The MIT License (MIT)", "Copyright (c) Microsoft Corporation", but the WavLM README does not say which licence covers checkpoints | Unclear. Treat the weights as share-alike and do not bundle them |
| CrisperWhisper | "cc-by-nc-4.0" | No. Optional research extra only |
| Filler-semi-CRF code | "MIT License", "Copyright (c) 2023 Ge Zhu" | Code yes. Weights trained on non-commercial PodcastFillers data are UNVERIFIED |
| DisVoice | "MIT License", "Copyright (c) 2019 J. C. Vasquez-Correa" | Code yes. Whether some of its features call Praat is UNVERIFIED |
| audEERING dimensional emotion model (wav2vec2-large-robust-12-ft-emotion-msp-dim) | "cc-by-nc-sa-4.0", "for research purpose only" | No |

Practical consequence: there is no permissive, bundle-able implementation of Praat-grade jitter, shimmer and HNR among the tools checked. The options are:
- a clean reimplementation from the published algorithm descriptions, validated against Praat in tests that are not shipped,
- an optional GPL extra, or
- dropping these measures from the default set.

Given Section 1, dropping them from the default set is defensible anyway.

---

## 5. Open datasets for arousal, stress or cognitive load

Requirement: download with no sign-in, request form or accepted terms.

| Dataset | What | Licence (source) | Access | Commercial use |
|---|---|---|---|---|
| RAVDESS (Zenodo 1188976) | 24 actors (12 F, 12 M), 1,440 speech files, 48 kHz 16-bit WAV, 8 emotions, two intensities | "Creative Commons Attribution Non Commercial Share Alike 4.0 International" (Zenodo page) | Direct file links. The page does not explicitly say no login, but none was requested | Forbidden. Share-alike applies to adaptations |
| CREMA-D | 7,442 clips, 91 actors (48 M, 43 F, ages 20 to 74), 6 emotions, 4 intensity levels | Open Database License plus Database Contents License (LICENSE.txt) | Audio is in git-lfs, about 7.55 GB, via the GitLab mirror or `git lfs clone`. The README asks GitHub users to "fill out this form", which reads as optional tracking. Sample rate not stated (16 kHz is UNVERIFIED) | The ODbL summary lists share, create and adapt with attribution and share-alike. It "doesn't address commercial use". Full ODbL text not read, so UNVERIFIED |
| TESS (Borealis doi 10.5683/SP2/E8H2MF) | 2 actresses, emotional words | "CC BY-NC 4.0" (Borealis dataset API). Files `"restricted":false`, `"fileAccessRequest":false` | Open | Forbidden |
| EmoDB 2.0.0 | 10 actors, German, 16 kHz | "CC0-1.0", usage "unrestricted" (audEERING dataset page) | Download channel not stated on the page. UNVERIFIED | Allowed under CC0 |
| WorkStress3D (Mendeley Data 10.17632/t93xcwm75r.10) | 20 workers, 7-day experience sampling, raw audio plus Empatica E4 signals and self-reports. Naturalistic, no stress induction | "CC BY 4.0" (Mendeley page) | "Download All" button. Whether login is needed was not confirmed (UNVERIFIED). Language not checked | Allowed with attribution |
| VOICES (arXiv 1804.05053) | Far-field re-recordings of LibriSpeech in noisy rooms. Not emotion | "Creative Commons BY 4.0" (abstract) | Not checked | Allowed. Useful for testing channel robustness, not for labels |

Excluded because access needs an agreement, a request or a fee:
- BESST speech-under-stress set (79 cases, cognitive-load RSPAN and cold-pressor tasks, 48 kHz). "The license agreement must be signed before the download link is provided." (Pešán et al. 2024, Sci Data, Europe PMC full text, read in part.)
- EMOVOME. Spanish real voice messages with valence and arousal labels. Audio needs an institution-signed agreement (Zenodo 10694370).
- IEMOCAP, MSP-Podcast, SUSAS (LDC), StressID, Ulm-TSST and the ComParE 2014 cognitive-load corpus. Not rechecked this session. UNVERIFIED, but widely known to need requests or fees.
- Elbanna et al. 2022 introduced five task-load speech sets (four cognitive, one physical). The passages I read do not state public availability (arXiv 2203.16637, read in part).

No open cognitive-load speech corpus meeting the no-sign-in rule was found. This is a gap the project may need to fill with its own consented recordings.

Licence implications (inference):
- Non-commercial and share-alike sets (RAVDESS, TESS) can be used in an open research project. Models trained on them should not ship inside the MIT package, and their weights should carry the dataset's terms.
- CC0 and CC BY sets (EmoDB 2.0, WorkStress3D) are the cleanest choices for shipped examples or tests.
- Acted emotion is not stress or deception. These sets test whether the measurement layer can detect arousal-related acoustic change at all. They cannot validate deception claims.

Stress-cue evidence for context:
- Under the MIST stressor, F0 rose (d = 0.52), voiced segments per second rose (d = 1.03), voiced segment length rose (d = 0.50) and jitter fell (d = -0.62). HNR (d = 0.44, p = .053) and shimmer did not change. Under Cyberball, which changes mood without a physiological stress response, nothing changed (Kappen et al. 2024, Sci Rep, PMC10918109, read in part: results and discussion).
- A systematic review of 39 studies found that stress was associated with higher F0 and intensity and shorter speech duration. Cognitive load was linked to higher F0 and intensity, with less clear F0 results. No consistent pattern was found for fear or anxiety (Schewski et al. 2025, PLOS ONE, PMC12289014, abstract only).

---

## 6. Explainability for paralinguistic classifiers

| Work | What is attributed | How faithfulness or reliability was tested | Key result |
|---|---|---|---|
| Pastor et al. 2023/2024, "Explaining Speech Classification Models via Word-Level Audio Segments and Paralinguistic Features" (arXiv 2309.07733, read in part: method, Tables 1 to 4). Code at github.com/elianap/SpeechXAI (licence not checked) | (a) Word-aligned audio segments, by leave-one-out masking. (b) Paralinguistic perturbations: pitch up and down, time-stretch, white noise, reverb | Comprehensiveness and sufficiency against a random-attribution baseline. Human plausibility | IEMOCAP emotion: comprehensiveness 0.508 (random 0.273) and sufficiency 0.311 (random 0.450). Word-level explanations beat random. Pitch perturbation "generally does not impact" the intent models. Noise and reverb did |
| Shen et al. 2025, "On the reliability of feature attribution methods for speech classification" (arXiv 2505.16406, read in part: setup, results, conclusion) | Frame or patch attributions on waveform, spectrogram and CNN embedding, plus word-aligned perturbation | Inter-seed agreement (ISA) across 9 fine-tuning seeds of wav2vec2-base, on gender ID, speaker ID and intent | High-resolution attributions are "generally unreliable". Even Integrated Gradients "does not surpass 50% inter-seed agreement for most tasks", and aggregating afterwards does not help. Word-aligned perturbation is reliable only for word-based tasks |
| Wagner et al. 2023, "Dawn of the transformer era in SER" (IEEE TPAMI, arXiv 2203.07378, read in part: abstract, method, discussion) | Model reliance on linguistic versus paralinguistic content | Feed synthesised speech without emotional intonation (TTS). Robustness augmentations. Gender fairness | Valence success "is based on implicit linguistic information". Models are fair at group level "but not towards individual speakers" |
| Dixit et al. 2024 (arXiv 2409.09511, read in part: methods, Table I) | eGeMAPS feature categories and WavLM dimensions | SHAP on a logistic-regression model over eGeMAPS. Probing: predict each eGeMAPS feature from the top WavLM dimensions. Speaker normalisation applied first | On acted RAVDESS and SAVEE, energy, frequency, spectral and temporal categories contribute "diminishing information ... in that order" |
| Nasr et al. 2025 (arXiv 2511.11691, abstract only) | Saliency regions linked to expert acoustic cues | Quantifies cue magnitudes inside salient regions | Claims better plausibility than plain saliency. Faithfulness method not read |
| EmoLIME, Hjuler et al. 2025 (arXiv 2504.05368, abstract only) | Frequency ranges, through LIME | Robustness across models and datasets | More consistent across models than across datasets |
| Tsangko et al. 2026 (arXiv 2606.07309, abstract only) | eGeMAPS-derived "concept tokens" given to audio LLMs | Interventions: shuffle, conflict, graded corruption | Gain degrades monotonically as token quality drops. An intervention-style test worth copying |
| Deception classifiers | Little explainability work found | None found | Systematic review of 81 ML deception studies reports accuracies of 51% to 100% and notes that real-life labelled data are scarce (Constâncio et al. 2023, PLOS ONE, abstract only). A speech-only system reached UA 63.7% on RLDD (Mihalache and Burileanu 2022, abstract only) |

What this means for the existing erasure tool (inference):
- 100 ms erasure patches on a paralinguistic task are exactly the "high-resolution" setting Shen et al. found unreliable. Before reporting any per-word attribution, check agreement across several seeds or model variants.
- Attribute at the level of aligned words and feature groups (prosody, voice quality, timing, lexical) by intervention. Examples: pitch-flatten a word, time-stretch it, or swap it for TTS of the same word. Do not rely on aggregated patch scores. Report comprehensiveness and sufficiency against random baselines, as Pastor et al. did.
- Run the Wagner TTS control. If the classifier keeps its output on prosody-free synthesised speech, it is reading words, not voice.

---

## 7. Recommended measurement stack

| Layer | Choice | Licence status |
|---|---|---|
| Audio input | Read the original file at native rate. Keep a separate 16 kHz copy only for Whisper. Reject or flag lossy input (MP3, AAC, Opus) and sample rates below 16 kHz. Record codec, rate, channels and estimated SNR in the output | librosa (ISC) or soundfile. soundfile's licence not checked, UNVERIFIED |
| Voice activity | Silero VAD as default. WebRTC VAD as a light fallback | MIT. MIT plus BSD-style |
| Words and timing | Existing Whisper transcript, re-aligned with MFA (best boundaries in Rousso 2024 and FA-Bench). Fallback: torchaudio `forced_align` with Apache-2.0 wav2vec2-base-960h. Never MMS_FA weights | MFA code MIT. English MFA model CC BY 4.0 (attribute). torchaudio BSD-2. wav2vec2-base Apache-2.0 |
| Filled pauses | VAD-active, ASR-silent gaps of 150 ms to 2 s as candidates (Zhu et al. 2022 logic). Optional CrisperWhisper for research users | Default path is MIT-only. CrisperWhisper CC-BY-NC, optional only |
| Timing features | Word duration, speech rate (syllables per second from dictionary syllables), articulation rate (pauses of at least 250 ms removed, threshold reported), silent-pause count and length, filled-pause count, response latency (two-channel recording preferred) | Own code |
| F0 | pYIN via librosa, in semitones relative to the speaker's baseline median. Report voicing fraction per word. Optional Praat F0 through Parselmouth as a cross-check | ISC. GPL extra optional |
| Loudness and spectral balance | Own implementations of loudness (relative only), spectral slope 0-500 and 500-1500 Hz, alpha ratio, Hammarberg index and CPPS, following the eGeMAPS and Hillenbrand definitions. Validate numerically against openSMILE and Praat in a separate, non-shipped test harness. Label outputs "eGeMAPS-style", not eGeMAPS | Own code. openSMILE used only locally for validation |
| Voice-quality perturbation (jitter, shimmer, HNR) | Off by default. Enabled only when the input passes a quality gate: lossless, at least 44.1 kHz, estimated SNR at least 30 dB, with at least 42 dB preferred | Optional Parselmouth extra (GPL) or a clean-room reimplementation |
| Normalisation | Per-speaker, per-session baseline z-scores with median and MAD. Raw values kept as well | Own code |
| Explainability hooks | Word-level and feature-group interventions, comprehensiveness and sufficiency, seed agreement | Own code |

Minimum recording quality for full-feature mode:
- WAV or FLAC, at least 44.1 kHz. Over 26 kHz is "recommended" for perturbation measures (Deliyski 2005b).
- Estimated SNR at least 30 dB, with at least 42 dB preferred (Deliyski 2005a).
- Ambient noise at most about 50 dBA (Lebacq 2017).
- Fixed mouth-to-microphone distance, ideally a headset (Awan 2024).
- AGC, noise suppression and "enhancements" off. Zoom "with enhancements" had the largest distortions in Weerathunge 2021.
- One channel per speaker.

Reduced mode for phone and laptop audio: F0, timing and within-session relative loudness only.

---

## 8. The three biggest technical risks

1. **Channel effects that mimic or mask arousal and stress.**
   - Lossy codecs and VoIP raise jitter and shimmer (Zhu 2010) and change HNR, H1-H2 and CPP (Cavalcanti 2021).
   - Platforms with enhancements distort every measure except mean F0 (Weerathunge 2021).
   - Microphones shift spectral balance by at least 175 Hz in centre of gravity (Noffs 2023).
   - Gain and distance change loudness (Busso 2013).
   - Remote calls also change how people speak: F0, intensity and CPPS were higher in remote sessions (Kondaurova 2026).
   - A noisy room or a codec switch mid-call can therefore look like rising "stress".
   - Mitigation: per-segment channel checks (bandwidth, SNR, clipping, codec), a same-session baseline, and automatic suppression of features that the detected channel cannot support.
2. **Timing and segmentation errors that become fake cues.**
   - Whisper words run about 150 ms early (FA-Bench 2026).
   - CTC aligners start late (Zolkepli 2026).
   - ASR drops fillers (Zhu 2022), which turns "um" into silent pause.
   - Pause metrics agree poorly across microphones (Noffs 2023).
   - Per-word windows of 100 to 300 ms are too short for stable jitter and shimmer.
   - Latency and pause cues, which deception research leans on, are the most exposed.
   - Mitigation: re-alignment, separate filler detection, a reported pause threshold, error bars from VAD and alignment uncertainty, and no voice-quality statistics on spans shorter than a set number of periods.
3. **Speaker and content confounds that survive into the explanations.**
   - Speaker normalisation helps most of the methods compared (Schuller 2015).
   - But acoustic "reliability" can largely be speaker identity (Chowdhury 2026).
   - Valence models quietly read words (Wagner 2023).
   - Frame-level attributions are unstable across seeds (Shen 2025).
   - Stress cues are paradigm-dependent and small. Cyberball changed none of them, and the largest MIST effect was d = 1.03 for voiced segments per second (Kappen 2024).
   - A per-word "deception heat-map" may therefore show the speaker's habits, the lexical content or attribution noise, not their state.
   - Mitigation: baseline-relative features only, TTS and pitch-flatten controls, seed-agreement checks, and claims limited to "acoustic change from this speaker's baseline", never "lying".

---

## 9. Reference list with reading status

Primary licence and tool pages (all fetched 2026-12-27):
- openSMILE LICENSE (github.com/audeering/opensmile), read in full by the fetch tool. opensmile-python LICENSE, read in full by the fetch tool.
- Praat README (github.com/praat/praat), read in part (licence section).
- Parselmouth LICENSE, read in part (header).
- librosa LICENSE.md, torchaudio LICENSE, Silero VAD LICENSE, pyannote-audio LICENSE, py-webrtcvad LICENSE, MFA LICENSE, unilm LICENSE, UniSpeech LICENSE, Filler-semi-CRF LICENSE, DisVoice LICENSE: each read in full by the fetch tool.
- Hugging Face model cards: pyannote/segmentation-3.0, pyannote/speaker-diarization-community-1, microsoft/wavlm-base-plus, facebook/hubert-base-ls960, facebook/wav2vec2-base-960h, nyrahealth/CrisperWhisper, audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim. Each read in part (licence, gating, key claims).
- fairseq MMS README, read in part (licence). torchaudio MMS_FA doc page, read in part. torchaudio 2.9 forced_align doc, read in part. pytorch/audio issue 3902, read in part.
- MFA English acoustic model v3.1.0 page, read in part.
- MFA PyPI and kalpy pages, search snippets only.
- openSMILE GeMAPS v01b and eGeMAPS v02 core LLD configs, read in full by the fetch tool.
- Silero VAD Quality Metrics wiki, read in full.
- GNU GPL FAQ, summary only, quoted entries UNVERIFIED.
- ODbL summary page, read in full.

Papers:
- Eyben et al. 2016, IEEE TAC 7(2):190-202. NOT read (access failed). Facts taken from configs and secondary sources.
- Deliyski, Shaw, Evans 2005a, J Voice, "Adverse effects of environmental noise...", PMID 15766847. Abstract only.
- Deliyski, Shaw, Evans 2005b, Logop Phoniatr Vocol, "Influence of sampling rate...", PMID 16147224. Abstract only.
- Jannetts et al. 2019, IJLCD, PMID 30779425. Abstract only.
- Fahed et al. 2025, J Voice, PMID 36379826. Abstract only.
- Awan et al. 2025, J Voice, PMID 37019804. Abstract only.
- Awan et al. 2024, JSLHR, PMID 38749007. Abstract only.
- Awan et al. 2025, Front Digit Health, PMC12283706. Abstract only.
- Barsties v. Latoszek et al. 2025, AJSLP, PMID 41037430. Abstract only.
- van der Woerd et al. 2020, JSLHR, PMID 33186510. Abstract only.
- Bottalico et al. 2020, J Voice, PMID 30471944. Abstract only.
- Lebacq et al. 2017, J Voice 31(5):550-556, PMID 28320627. Abstract only.
- Cavalcanti et al. 2021/2023, J Voice 37(2):162-172, PMID 33451892. Abstract only.
- Zhu et al. 2010, Folia Phoniatr Logop 62(6):288-296, PMID 20588051. Abstract only.
- Weerathunge et al. 2021, JSLHR 64(7):2586-2599, PMID 34157251. Abstract only.
- Tran et al. 2022, Interspeech, PMID 39493500. Abstract only.
- Tran et al. 2026, JSLHR 69(8):3541-3552, PMID 42485489. Abstract only.
- Oreskovic et al. 2024, JMIR, PMC11058552. Abstract only.
- Zhang, Jepson, Lohfink, Arvaniti 2021, JASA, PMC8269758. Abstract only.
- Zhang, Jepson, Chuang 2024, arXiv 2404.17022. Abstract only.
- Dagtan 2026, Phonetica, PMID 43242042. Abstract only.
- Noffs et al. 2023, PMC11309067. Abstract only (full abstract text).
- Kondaurova et al. 2026, JASA, PMID 41979445. Abstract only.
- Skowronski et al. 2015, J Voice, PMID 25944288. Abstract only.
- Heller Murray et al. 2022, J Voice, PMID 36210224. Abstract only.
- Carson et al. 2003, J Voice, PMID 12705815. Abstract only (truncated).
- Rousso et al. 2024, arXiv 2406.19363. Read in part (methods, Tables 1 to 3).
- Chu et al. 2026 (FA-Bench), arXiv 2609.32396. Read in part (results, conclusions).
- Zolkepli 2026, arXiv 2610.17782. Abstract only.
- Wagner and Zusag 2026, arXiv 2610.22583. Abstract only.
- Huang et al. 2024, arXiv 2406.02560. Abstract only.
- Bain et al. 2023 (WhisperX), arXiv 2303.00747. Abstract only.
- Window size VAD study, arXiv 2601.17270. Read in part (results, limitations).
- de Jong and Wempe 2009, BRM, PMID 19363178. Abstract only.
- Illner et al. 2022, JSLHR, PMID 35302874. Abstract only.
- Arzbecker and Tjaden 2026, JASA, PMID 42268776. Abstract only.
- Iwarsson et al. 2023, LPV, PMID 34672858. Abstract only.
- Bradlow et al. 2017, JASA, PMC5848867. Read in part (passage).
- de Jong and Bosker 2013, DiSS. Search snippets only, UNVERIFIED.
- Zhu, Caceres, Salamon 2022, arXiv 2203.15135. Read in part (sections 1 to 3, 5, Table 1).
- Zusag et al. 2024 (CrisperWhisper), arXiv 2408.16589. Not read. Model card only.
- Schuller et al. 2015, ACII extended abstract. Read in full.
- Busso et al. 2013, IEEE TAC 4(4):386-397. Read in part (abstract, introduction).
- Gat et al. 2022, arXiv 2202.01252. Read in part (Table 1, Section 4).
- van Niekerk et al. 2021, arXiv 2108.00917. Abstract only.
- Chowdhury 2026, arXiv 2607.17452. Abstract only.
- Kappen et al. 2024, Sci Rep, PMC10918109. Read in part (results, discussion).
- Schewski et al. 2025, PLOS ONE, PMC12289014. Abstract only.
- Pešán et al. 2024 (BESST), Sci Data, PMC11557825. Read in part (data records, access).
- Dogan et al. 2024 (WorkStress3D), Data in Brief, PMC10981000. Read in part (specifications, protocol).
- Elbanna et al. 2022, arXiv 2203.16637. Read in part (introduction, references).
- Richey et al. 2018 (VOICES), arXiv 1804.05053. Abstract only.
- Pastor et al. 2023, arXiv 2309.07733. Read in part (method, Tables 1 to 4).
- Shen et al. 2025, arXiv 2505.16406. Read in part (setup, results, conclusion).
- Wagner et al. 2023, IEEE TPAMI, arXiv 2203.07378. Read in part (abstract, method, discussion).
- Dixit et al. 2024, arXiv 2409.09511. Read in part (methods, Table I).
- Nasr et al. 2025, arXiv 2511.11691. Abstract only.
- Hjuler et al. 2025, arXiv 2504.05368. Abstract only.
- Tsangko et al. 2026, arXiv 2606.07309. Abstract only.
- Constâncio et al. 2023, PLOS ONE, PMC9910662. Abstract only.
- Mihalache and Burileanu 2022, Sensors, PMC8839638. Abstract only.

Dataset pages:
- RAVDESS Zenodo 1188976, read in part.
- CREMA-D LICENSE.txt and README.md, read in full by the fetch tool.
- TESS Borealis API, read in part (first 100k characters).
- EmoDB audEERING page, read in part.
- EmoDB 2.0 Interspeech 2025 page, abstract only.
- EMOVOME Zenodo 10694370, read in part.
- WorkStress3D Mendeley page, read in part.
- PodcastFillers Zenodo, search summary only.
- Telephone bandwidth facts, search snippets only, UNVERIFIED.
