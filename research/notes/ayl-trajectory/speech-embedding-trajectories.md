# Speech as a trajectory through the embedding spaces of speech models

Written 2026-12-30. This file does not repeat `research/notes/ayl-model/foundation-models-llm.md`. That note already covers deception classifiers, the Sharon et al. finding that ASR encoders absorb prosody within a few layers (arXiv 2611.02602), the de la Fuente and Jurafsky suprasegmental layer study (arXiv 2408.13678), the Pešán et al. lexical shortcut in HuBERT cognitive-load models (arXiv 2403.07767), and speaker embeddings for stress (arXiv 2306.05915). Those are only pointed to here.

How claims are tagged:
- "Verified (full text: ...)" means I read that passage or table in the paper itself, through the Firecrawl research index.
- "Verified (abstract only)" means I read the paper's own abstract and nothing else.
- "Unverified (why)" means I could not check it.

No number below is invented. Every number was copied from the passage named.

---

## 1. Which papers measure trajectory geometry (speed, curvature, path length, dwell time, recurrence, entropy) in SSL or ASR encoder spaces, and what did it reveal?

### Takeaway
A small body of work treats a speech model's frame sequence as a path and measures its shape. Four findings are solid. (a) Trained speech models straighten speech trajectories layer by layer: about 40 degrees less curvature from bottom to top of WavLM, and none in an untrained copy. (b) Inside each word, HuBERT and nine other models trace a near-circle in a 2-D subspace, one turn per word. (c) Frame-to-frame speed, measured on the unit sphere, spikes at splice points. With no training at all, that spike detects partly faked audio at 8.08 percent EER. (d) A next-frame predictor trained only on real speech generalises to unseen fakes far better than a pooled average vector (DE2024 EER 30.35 against 52.52 percent). Recurrence and entropy of vocal trajectories have been applied to depression, but on hand-made acoustic features, not SSL frames. I found no paper that measures trajectory geometry in SSL or Whisper space for deception, stress or any within-speaker state change.

### Cited Findings
**Curvature across layers (straightening)**
- WavLM: "Along the network hierarchy, trajectory curvature decreases by roughly 40° in the trained model", and "no such effect was evident in the untrained version of the same architecture". Reversed speech reduced the straightening in the middle layers. Scrambled speech (same amplitude spectrum, phase destroyed) "substantially reduced temporal straightening". White noise gave the least straightening., Verified (full text: Results, "Temporal straightening is tailored to the statistics of natural speech"), [PMC13345124, "The human language processing system straightens natural speech"](https://pmc.ncbi.nlm.nih.gov/articles/PMC13345124/)
- In the same study, downsampling WavLM activations raised curvature: "slower sampling rates were associated with higher curvature". The fMRI straightening effect along the human cortical hierarchy was "modest (~ 5–15°)". The authors propose that "local departures from smooth trajectories could provide a geometric signature of surprisal". That last point is a hypothesis, not a result., Verified (full text: Results and Discussion), [PMC13345124](https://pmc.ncbi.nlm.nih.gov/articles/PMC13345124/)
- InsideSSL (LibriSpeech test-clean, 2,620 utterances) measured per-layer curvature, entropy and invariance. Their curvature is described as "the average curvature of the representation manifold", "a proxy for the linearity of the data space". For WavLM and HuBERT, curvature starts high (about 1.4) in early layers and falls to about 1.2 in deep layers. The authors read this as the network "unfolding" the manifold. Curvature profiles correlate above 0.96 across HuBERT, WavLM and UniSpeech. Normalised entropy runs from about 0.82 to about 0.75. Wav2Vec2-base shows an "entropy collapse" at layer 11. In a HuBERT training run, curvature first jumps from about 1.16 to about 1.42, then the deep layers (beyond 40 percent of depth) relax. A mel-spectrogram baseline has the lowest curvature., Verified (full text: sections 3.1 to 3.3), [arXiv 2607.06392](https://arxiv.org/abs/2607.06392). The exact curvature formula lives in the code they adapted ("information_flow" repository), which I did not read. Whether it is curvature over time or over tokens inside a layer is therefore unverified.

**Rotation inside words (circular trajectories)**
- Average HuBERT layer-9 frames for words of the same length "follow a nearly complete rotation from word onset to word offset" in a 2-D "temporal subspace". Rotation angle is linear in the elapsed fraction of the word (R² = 0.983). The pattern appears in all ten trained models tested, including the Whisper-base encoder and Mimi. It is absent in log-Mel features and in an untrained Whisper encoder, and weaker in an untrained HuBERT. The top two components explain 54 to 79 percent of the variance of the duration-group centroids. Words were 100 to 700 ms., Verified (full text: sections I, II-A to II-D, Table I), [arXiv 2610.16273](https://arxiv.org/abs/2610.16273)
- The rotation is consistent enough in single words to segment speech. Rotary Segmentation reaches a 64.3 percent boundary F-score on LibriSpeech. The best earlier method, which segments at peaks of frame-to-frame dissimilarity, reached a 43.9 percent boundary F-score and a 16.9 percent token F-score. "Supervision is needed to identify a good subspace.", Verified (abstract and section I), [arXiv 2610.16273](https://arxiv.org/abs/2610.16273)

**Speed (first-order dynamics) as a forensic signal**
- TRACE takes WavLM-Large layer 18 frames at 50 Hz and L2-normalises them onto the unit sphere ("to isolate the directional, phonological content of each frame" from loudness and recording level). It then computes the chord distance between consecutive frames. Splice points produce "a localized spike". Summary statistics include RMS, a 500 ms sliding-window maximum, multi-scale differences and the mean turning angle between consecutive displacement vectors. The authors say the angle statistic helps cross-lingual transfer. Second-order differences "reduce to near-chance performance at the optimal encoder layer". Fusion weights were grid-searched on the PartialSpoof dev set., Verified (full text: sections 3.1 to 3.4), [arXiv 2604.01083](https://arxiv.org/abs/2604.01083)
- TRACE results: 8.08 percent EER on PartialSpoof. On LlamaPartialSpoof, 24.12 percent EER against 24.49 percent for a supervised baseline, "without any target-domain data"., Verified (abstract only), [arXiv 2604.01083](https://arxiv.org/abs/2604.01083)

**Predictability of the path (next-frame prediction)**
- A causal LSTM was trained to predict the next Wav2Vec2-Large-AntiDeepfake frame, on the 2,580 real utterances of ASVspoof 2019 LA only. The anomaly score is the mean squared next-frame prediction error. It was compared with a "static" baseline: distance of the mean-pooled vector from the real-speech centroid. EER (percent), static against Stage 1 (real-only trajectory model): ASVspoof 2019, 1.51 against 2.57. In-the-Wild, 4.03 against 4.84. MLAAD-EN, 22.86 against 5.71. DE2024, 52.52 against 30.35. In the authors' words, "On near-domain benchmarks, static and dynamic approaches perform comparably", and the gain appears on the harder cross-corpus sets., Verified (full text: sections III to V, Table II), [arXiv 2608.13817](https://arxiv.org/abs/2608.13817)
- Two caveats the same paper states. The backbone was post-trained on synthetic speech that includes ASVspoof, Codecfake and MLAAD fakes, so "only In-the-Wild and DE2024 are fully out-of-distribution for the backbone". Silences over 500 ms were replaced by 200 ms pauses to remove a known padding shortcut., Verified (full text: section IV-A, Table II footnote), [arXiv 2608.13817](https://arxiv.org/abs/2608.13817)
- A "speaker world model" maps frozen WavLM-Large frames to speaker, content and environment states and predicts how they evolve over time. Its speaker-state prediction residual does zero-shot speaker change detection at F1 0.451 on AMI with a 0.5 s collar, against 0.340 for "a matched embedding-based signal"., Verified (abstract only), [arXiv 2612.39660](https://arxiv.org/abs/2612.39660)

**Recurrence, entropy and Lyapunov measures (not on SSL frames)**
- Depression on DAIC-WOZ (142 participants). Recurrence features of frame-level COVAREP trajectories (74 channels) gave a mean cross-validated AUC of 0.689, and a pooled AUC of 0.665 (95 percent CI 0.568 to 0.758). The permutation p was 0.004., Verified (abstract only), [arXiv 2604.26242](https://arxiv.org/abs/2604.26242)
- Same author, same set: static pooling AUC 0.593, trajectory dynamics 0.637, entropy features 0.646 (nested CV 0.615, permutation p = 0.017)., Verified (abstract only), [arXiv 2604.26998](https://arxiv.org/abs/2604.26998)
- Lyapunov spectra of LLM embeddings of interview transcripts (text, not audio) separate psychotic from healthy speech., Verified (abstract only), [arXiv 2602.16273](https://arxiv.org/abs/2602.16273)
- Recurrence quantification on raw-signal phase space added up to 5.7 points (speaker-dependent) and 10.7 points (speaker-independent) of unweighted accuracy for emotion recognition, when fused with standard features., Verified (abstract only), [arXiv 1811.04133](https://arxiv.org/abs/1811.04133)

**The animal-vocalisation origin of "trajectories in latent space"**
- Sainburg, Thielk and Gentner project rolling spectrogram windows (1 ms to 200 ms) of birdsong into UMAP, so each bout becomes a continuous path. For 56 song bouts by one male starling, "the broad structure of song bouts are highly repetitive across renditions, but contain elements within each bout that are variable across bout renditions". They argue continuous trajectories are "robust to errors and biases in segmenting and categorizing syllables". Human speech was among the datasets with "low clusterability"., Verified (full text: "Latent trajectories" sections and Methods "Projections"), [PLoS Comput Biol 2020, PMC7591061](https://pmc.ncbi.nlm.nih.gov/articles/PMC7591061/)
- In songbird premotor nuclei, neural population activity during singing lies on "low-dimensional neural manifolds" with "temporally structured trajectories" that predict syllable transitions. This is brain activity, not sound., Verified (abstract only), [PMC11261980](https://pmc.ncbi.nlm.nih.gov/articles/PMC11261980/)

### Inferences
- The method the request describes (track one speaker's path through the space and flag when it leaves its usual region) exists in published work under other names: next-frame prediction residuals, speed spikes, and DTW distance to a reference. It has been shown for fakes, splices, speaker changes and accent distance, but not for any change in a person's state. That is both the opening and the risk.
- Speed is the one trajectory measure with strong evidence at frame level. Curvature has been measured mainly as an average over a corpus. Second-order (acceleration-like) features failed in TRACE. A trajectory feature set should therefore start from speed and predictability, and treat curvature as exploratory.
- Trained models straighten speech, so a speaker's path should be smooth and predictable in middle-to-upper layers. A stable within-speaker "residual" (how badly a model trained on that speaker's own truthful speech predicts the next frame) is a direct way to apply the Stage 1 deepfake idea to one person. This is my design inference. No paper tested it on real human state changes.
- The deepfake trajectory model gained most where pooled vectors failed. On easy, matched data, pooled vectors were as good or better. Any "trajectory beats pooling" claim for AYL needs the same paired comparison on identical features.

### Gaps
- No study found that measures speed, curvature, dwell time or recurrence in SSL or Whisper frames for deception, stress, cognitive load or emotion change.
- The InsideSSL curvature formula was not read. Neither were the TRACE per-model and per-layer tables.
- No recurrence or entropy study on SSL frames (as opposed to COVAREP or raw signals) was found.
- I did not find the exact "five-dimensional birdsong" visualisation the request mentions. Sainburg et al. (2D and 3D UMAP) is the closest primary source I could read. Goffinet et al. 2021 (eLife, "Low-dimensional learned feature spaces quantify individual and group differences in vocal repertoires", [PMC8213406](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/)) is unverified: only the title and a cut-off abstract were seen.

---

## 2. How similar are repeated productions of the same word by one speaker in these spaces, and what moves them (prosody, context, state)?

### Takeaway
Repeated tokens of one word do not land on one point, even from the same speaker. With true word boundaries and the best SSL features, word clusters are only 80 to 90 percent pure. The authors show the bottleneck is "representation variability across segments of the same word type", not the clustering method. The largest known source of that variability is phonetic context (coarticulation). It costs 300 to 400 percent more ABX error than changing speaker does. Speaking style and prosody also move tokens. In the Whisper encoder, style is linearly decodable (about 83 percent, 7 styles) even though the overall geometry hardly changes (CKA 0.92 to 1.00). Mood state moves a person's speaker embedding: across repeat visits, the bigger the change in depression score, the lower the similarity to the same person's earlier embedding. No paper measured how much one speaker's repeated tokens of a word spread out in SSL space as a function of their own state.

### Cited Findings
**How tight are same-word clusters**
- Unsupervised lexicon learning on LibriSpeech test-clean with gold word boundaries. The best system (continuous SSL features, DTW, graph clustering) reaches NED 5.2 percent, purity 89.3 percent and V-measure 89.1 percent. It takes 123,630.9 s, against 484.0 s for mean-pooled features with graph clustering (purity 89.6, V-measure 90.3). "None of them achieve a perfect lexicon, even when provided with a ground-truth word segmentation.", Verified (full text: Table 2 and section 4), [arXiv 2510.09225](https://arxiv.org/abs/2510.09225)
- Controlled test in the same paper. Starting k-means at the exact true clusters still gives worse purity after it runs (88.4 down to 81.5). The authors conclude "embeddings of the same word type are not close to all the other instances of that word". Replacing every token with its word's mean embedding (plus a little noise) gives 100 percent purity. Their verdict: "representation variability across segments of the same word type-rather than clustering-is the primary factor limiting performance". Their introduction notes that word tokens vary "even when produced by the same speaker"., Verified (full text: abstract, section 1, section 5, Table 4), [arXiv 2510.09225](https://arxiv.org/abs/2510.09225)
- On Mandarin, an English-only WavLM-Large gives purity 63.3 to 68.3 percent, against 80.5 to 82.8 percent for a Mandarin-trained HuBERT-Large. Token consistency depends strongly on the pre-training language., Verified (full text: Table 3), [arXiv 2510.09225](https://arxiv.org/abs/2510.09225)

**What moves tokens: context**
- ZeroSpeech ABX on LibriSpeech. Phone discrimination error rises from 2.13 percent (same neighbouring phones) to 8.04 percent (free context) for HuBERT. Across systems "the typical case is a 300-400% drop in performance on a context-independent (versus a context-specific) phoneme discrimination task, far larger than the gap seen for speaker-independence or for clean versus less-clean speech". Blurring frames over 7 frames raised HuBERT's free-context error to 15.34 and lowered word-embedding MAP from 48.25 to 42.90., Verified (full text: sections 3, 6 and 7, Table 3), [arXiv 2210.15775](https://arxiv.org/abs/2210.15775)
- The ABX measure itself is a frame-level trajectory distance. Each token's frame sequence is aligned by DTW, and frame dissimilarities (angular or KL) are averaged along the path., Verified (full text: section 2), [arXiv 2210.15775](https://arxiv.org/abs/2210.15775)

**What moves tokens: speaker and style (prosody)**
- Single-word utterances from Multilingual LibriSpeech (96,210 training tokens, 180 speakers, speakers disjoint across splits). HuBERT features were distilled into a word space and a "style" space. The word space clusters by word (AP about 0.90, Fisher about 6.28, AMI with word labels 0.94). The style space carries 97.9 percent linear speaker accuracy but in a "diffuse topology". It keeps lexical variance (Fisher 0.86) that a linear probe recovers at only 0.17 percent. Permutation importance over eGeMAPS shows word embeddings "partition by vocal tract filters" and style embeddings "by F0 dynamics". The authors warn that linear probes can miss structure that is still there., Verified (full text: abstract, sections III-A, IV-B, V-A, Tables I and V), [arXiv 2611.09313](https://arxiv.org/abs/2611.09313)
- Expresso: the same sentences read in 7 styles (confused, default, enunciated, happy, laughing, sad, whisper) by 4 speakers, with leave-one-speaker-out probes. In Whisper-large-v2, CKA between style pairs stays "between 0.92 and 1.00 throughout all 32 encoder layers". Yet linear style accuracy "rises monotonically from ∼51% at layer 0 to ∼83% at layer 31" (enc_24 83.46, enc_31 81.60; chance 14.3). The authors' lesson: "high CKA does not imply absence of information". They also say "Mean pooling discards temporal dynamics that may matter for styles like laughing"., Verified (full text: sections 4, 5.1, 5.2 and 6.6, Appendix C Table 4), [arXiv 2609.00727](https://arxiv.org/abs/2609.00727)
- In wav2vec2 models for four languages, "the subspaces encoding phones, tones, and speakers are largely orthogonal"., Verified (abstract only), [arXiv 2506.10855](https://arxiv.org/abs/2506.10855)
- In word segments, "the frame-level representations within each word segment are not all equally informative"., Verified (abstract only), [arXiv 2307.00162](https://arxiv.org/abs/2307.00162)
- Word-level pronunciation distances from Transformer SSL features match human judgements better than phonetic transcriptions or MFCCs. They are best from "one of the middle hidden layers", and they capture "intonational and durational differences"., Verified (abstract only), [arXiv 2011.12649](https://arxiv.org/abs/2011.12649)

**What moves a speaker's representation: state**
- Depression. Longitudinal recordings from 65 people, with MADRS scores varying between visits. "As the difference in the MADRS score increases, the cosine similarity value decreases", and same-speaker verification EER increases. The authors note the samples are skewed towards small score differences, which makes the large-difference end of the curve noisy. No effect size or correlation coefficient appeared in the passages I read. The embeddings were x-vector, ECAPA-TDNN and d-vector, not SSL frames., Verified (full text: Methods "Analysis of longitudinal data", Results "Effect of depression on speaker embeddings in longitudinal data", Dataset), [Sci Rep 2023, PMC10333314](https://pmc.ncbi.nlm.nih.gov/articles/PMC10333314/)
- Vocal fatigue. In one lecturer's 19 lectures (27 h), low-dimensional maps of x-vector, ECAPA-TDNN and wav2vec 2.0 embeddings "capture information about the change in vocal characteristics of a speaker during prolonged voice usage". A three-class test (first, middle and last 10 minutes) showed "almost no misclassifications" between first and last, with the middle confused both ways, consistent with "a gradual change"., Verified (full text: abstract, sections 3 and 5.4, Figure 5), [arXiv 2204.03428](https://arxiv.org/abs/2204.03428)

**Distances between whole-utterance trajectories of the same content**
- HuBERT-base layer 12 frames, reduced by t-SNE to 3-D, mutually normalised, and compared by DTW (normalised by combined length). Two talkers saying the same sentence: "the L2 trajectories ... deviate at several points, whereas the two L1 trajectories ... track each other very closely". L2 talkers are more loosely clustered. An L2 talker's distance from L1 talkers predicts lower intelligibility. In standardised regressions, the distance had "a larger effect size than any other significant predictor" (rate, pauses, pitch, vowel dispersion, MFCC-DTW). "Nearly any other layer could have been employed with comparable results.", Verified (full text: sections II, III, IV, V-B and V-C), [JASA 2024, PMID 38904539, doi 10.1121/10.0026358](https://doi.org/10.1121/10.0026358). The regression coefficients themselves were not in the passages I read.

### Inferences
- For a within-speaker deviation detector, the word (and its neighbouring phones) is the dominant source of trajectory variation. A truthful baseline and a test answer can only be compared fairly on matched words or matched phone contexts, or after explicitly modelling context. Otherwise "deviation" will mostly measure that the person said different words. This repeats, at frame level, the lexical shortcut that Pešán et al. found in HuBERT cognitive-load models (see the earlier note).
- Prosody and style are in the representation, but not as a global shape change. In Whisper they sit in a small, linearly readable subspace (high CKA, high probe accuracy). Raw cosine or DTW distance in the full space will be dominated by phonetic content. A style or speaker-state subspace (learned probe, or a style branch like the ACL one) should come before any distance.
- State changes (mood, fatigue) do move a person's representation, so a speaker's own baseline is a meaningful reference. But the same direction of movement is produced by several states. Nothing here shows that deception moves it in a specific, separable direction.

### Gaps
- No study found that measures the spread of one speaker's repeated tokens of the same word in SSL or Whisper space across sessions, emotions or stress levels, with numbers.
- No study found that separates "same speaker, same word, same context, different state" from "same speaker, same word, different context". Expresso (same text, different style, same speaker) is the closest design, but it used mean pooling and only 4 speakers.
- The JASA trajectory paper's effect sizes (beta values, pseudo-R²) were not read.

---

## 3. Which clinical or affective studies detect within-speaker change from embedding dynamics, with what effect sizes and what controls for channel and words?

### Takeaway
Few, and most are small. The clearest within-speaker embedding result is vocal fatigue. One speaker's lectures were classified as early or late at 82 to 85 percent accuracy from wav2vec 2.0 or speaker embeddings. This only worked after per-recording normalisation and temporal smoothing, which improved accuracy by about 20 percent relative. Transfer to one other similar speaker was 70 to 76 percent. Depression changes move speaker embeddings within a person (65 people), but the effect size was not reported. Medication-state change in Parkinson's disease (OFF against ON levodopa) is detectable within patients (AUC 0.81 to 0.86), but with hand-made acoustic features, not embeddings. In serious mental illness, models trained on each person's own data tracked clinician ratings much better than population models (rho 0.78 against 0.44). Channel is controlled mainly by keeping one microphone and room, or by per-recording or per-speaker normalisation. Words are controlled by fixed tasks (reading, digit span, sustained vowels) or by limiting to a fixed length. Several corpora show the speaker-identity trap: too many samples per speaker in too narrow a range of states lets models learn who, not how.

### Cited Findings
**Within-speaker change from neural embeddings**
- Vocal fatigue (Bayerl et al.). Single non-native male lecturer, 19 lectures of 67 to 91 minutes, constant recording setting. SVMs on embeddings. Best accuracies: x-vector 81 percent, ECAPA-TDNN 85 percent (60 s smoothing window, recording normalisation), wav2vec 2.0 82 percent. "Recording normalization improved the accuracy scores of the best models by 25% (x-vector), 18% (ECAPA-TDNN), and 21% (W2V2)." Smoothing windows over 60 s hurt. An openSMILE baseline reached at best 74 percent with 120 s windows. Transfer to a different male lecturer in a different but constant room gave 72, 70 and 76 percent. The authors list as limits a single voice, a narrow range of topics and a constant recording environment., Verified (full text: abstract, sections 3, 3.1, 5.2 to 6), [arXiv 2204.03428](https://arxiv.org/abs/2204.03428). The search index's abstract says "after only 50 minutes of continuous speaking", while the full-text abstract says "after 40 minutes". The two versions disagree, and I report both.
- Depression and speaker identity (Dumpala et al.). Longitudinal subset of 65 participants. Within-person cosine similarity of speaker embeddings falls, and same-speaker EER rises, as the change in MADRS grows. Cross-sectional results combined with OpenSMILE: severity RMSE 6.01 (DAIC-WOZ) and 6.28 (VocalMind); balanced accuracy 66 and 64 percent., Verified (full text: Methods, Results; numbers from abstract), [PMC10333314](https://pmc.ncbi.nlm.nih.gov/articles/PMC10333314/)
- Personalised mental-state tracking. 47 patients, 1,101 phone calls, 117 h. Individually trained models correlated with provider global ratings at rho = 0.78, population models at rho = 0.44. Features were "features of speech", not SSL embeddings., Verified (abstract only), [PLoS One 2020, PMC6961853](https://pmc.ncbi.nlm.nih.gov/articles/PMC6961853/)
- YouthDASS (over 1,000 samples, up to two months per person, ages 18 to 30). A population model with per-person incremental adaptation beat population-only models: individual-level RMSE 6.95 (depression), 7.15 (anxiety), 4.95 (stress) on DASS-21., Verified (abstract only), [PMC13287071](https://pmc.ncbi.nlm.nih.gov/articles/PMC13287071/)
- InertiaMPDD learns "healthy next-state patterns" with a latent predictor on pretrained multimodal features. It uses "reference deviation, residual decay rate and a Jacobian spectral descriptor" as candidate biomarkers. Fusion reaches F1 98.41 percent on D-Vlog and 84.98 percent on LMVD. The descriptors alone "discriminate weakly on AVEC2014"., Verified (abstract only), [arXiv 2611.16647](https://arxiv.org/abs/2611.16647)

**Parkinson's disease: within-patient change (mostly hand-made features)**
- 51 patients recorded ON and OFF medication. Acute levodopa effects: F0 standard deviation (p = 0.03, effect size 0.47), intensity slope (p = 0.02, 0.49), LTAS mean (p = 0.01, 0.35). Medication-state transitions detected with AUC 0.86., Verified (abstract only), [npj Parkinson's Dis 2025, PMC12217330](https://pmc.ncbi.nlm.nih.gov/articles/PMC12217330/)
- In contrast, 60 early-stage patients showed "No speech alterations from OFF to ON state" on seven dysarthria measures, even in good motor responders., Verified (abstract only), [PMC8901688](https://pmc.ncbi.nlm.nih.gov/articles/PMC8901688/). The two studies disagree on whether levodopa changes speech at all. Stage of disease and feature set differ.
- ON against OFF classification in 25 patients: accuracy 0.89 (picture description), 0.84 (reverse counting), 0.60 (diadochokinetic rate). The picture task worked partly through word choice ("more likely to use action words in ON")., Verified (abstract only), [PMC7293295](https://pmc.ncbi.nlm.nih.gov/articles/PMC7293295/)
- Sustained /a/, /o/, /m/ in 24 patients OFF and ON: SVM AUC 0.81., Verified (abstract only), [PMC8007086](https://pmc.ncbi.nlm.nih.gov/articles/PMC8007086/)
- Longitudinal mPower voice (58,247 recordings) modelled as continuous severity trajectories with a domain-adaptive transformer., Verified (abstract only, no effect size seen in the part read), [PMC13385221](https://pmc.ncbi.nlm.nih.gov/articles/PMC13385221/)

**Distance from a healthy reference in SSL space (between-speaker, but trajectory-based)**
- Dysarthria severity without training on dysarthric speech. Phone-level HuBERT embeddings were scored by d-prime along phonological contrast directions estimated from healthy controls only. 890 speakers, 10 corpora, 5 languages, 3 causes (PD, cerebral palsy, ALS). All five consonant features correlate with severity (random-effects rho -0.50 to -0.56)., Verified (abstract only), [arXiv 2604.10123](https://arxiv.org/abs/2604.10123)
- ART-NAD and NAD are reference-audio intelligibility scores: multivariate DTW distance between a test utterance and one or more references. NAD uses wav2vec2 frames; ART-NAD uses nine articulatory tract-variable trajectories predicted from them. Both reach an average speaker-level Pearson r = 0.71 across 20 protocols, six datasets and five languages., Verified (abstract only), [arXiv 2609.24046](https://arxiv.org/abs/2609.24046)
- Post-stroke dysarthria in Telugu: intelligibility "measured as the Dynamic Time Warping (DTW) distance between patient and reference embeddings" from wav2vec2-XLSR-53-Telugu., Verified (abstract only, one-line abstract), [PMID 43233007](https://pubmed.ncbi.nlm.nih.gov/43233007/)

**Cognitive load, sleepiness, intoxication**
- Mental effort in 2,764 adults (backward digit span, remote). Acoustic features were "normalized within each subject". High load meant trials above 0.6 of each person's maximum span. Train, test and validation sets held different participants. Gradient boosting AUC 0.99 on validation over all spans, and 0.95 on four-digit utterances only. The four-digit subset is a partial control for utterance length and wording. Features were acoustic, not embeddings., Verified (abstract only), [PMC10435853](https://pmc.ncbi.nlm.nih.gov/articles/PMC10435853/)
- Sleepiness corpora: authors of a corpus review found that one major corpus has "too many samples per speaker" in "a too restrained diversity of sleepiness states". This "creates an intrinsic link between the identity of speakers and their KSS levels, that prevents algorithms from learning the impact of sleepiness through voice"., Verified (full-text passage returned by the index), [PMC8521834](https://pmc.ncbi.nlm.nih.gov/articles/PMC8521834/)
- HuBERT features from 1,828 Voiceome participants detected sleepiness at 80.07 to 81.13 percent accuracy, depending on speech task., Verified (abstract only), [arXiv 2111.14684](https://arxiv.org/abs/2111.14684)
- Intoxication: the only speaker-normalised system found is pre-SSL (speaker-normalised hierarchical functionals and GMM supervectors)., Unverified (abstract cut off in the index), [PMC3872081](https://pmc.ncbi.nlm.nih.gov/articles/PMC3872081/)

**Baselining in human deception research (no audio embeddings)**
- 179 participants lied or told the truth about a mock crime. Some interviews included a truthful baseline. "Surprisingly, we found no evidence that verbal deviations from a baseline can be used as effective indicators of deception.", Verified (abstract and discussion passage), [Acta Psychol 2024, PMID 38070326](https://pubmed.ncbi.nlm.nih.gov/38070326/)
- Within-statement baseline comparison for verbal lies., Unverified (abstract cut off in the index), [PMC8451647](https://pmc.ncbi.nlm.nih.gov/articles/PMC8451647/)
- In a within-subjects design (truthful account, then rewritten with embedded lies; 2,088 statements), fine-tuned Llama-3-8B reached 64 percent accuracy. Embedded lies were about one third of a deceptive statement and showed "minimal linguistic differences" from the truth., Verified (abstract only), [arXiv 2501.07217](https://arxiv.org/abs/2501.07217)

### Inferences
- Within-speaker designs work when the state is strong, slow and physical: fatigue over an hour, medication cycles, mood across weeks. Deception is brief and has no agreed physical cause. The best direct human test of "deviation from one's own baseline" (Bogaard et al. 2024) found nothing in verbal content. No acoustic-embedding version of that test exists.
- Per-recording or per-speaker normalisation is the single largest documented gain in within-speaker embedding work (about 20 percent relative for fatigue). It is also a channel control. A per-speaker z-score of embeddings, computed on that speaker's baseline in the same session and with the same microphone, should be a default, not an option.
- The sleepiness corpus warning applies directly to any AYL training set. If each speaker contributes many clips with mostly one label, a model can score well by recognising speakers. Splits must be by speaker. The truthful baseline and the test answers must come from the same session.

### Gaps
- No clinical or affective study found that uses SSL or Whisper frame trajectories (speed, curvature or DTW to the same person's earlier speech) to detect within-speaker change and reports an effect size.
- The depression longitudinal analysis gave curves but no coefficient in the passages I read.
- No SSL-based intoxication study was found.
- No embedding-based deception study with a within-speaker truthful baseline was found.

---

## 4. Which layers of Whisper or WavLM carry prosody and paralinguistic state, and does any work use frame-level trajectory distances (for example DTW between embeddings) rather than pooled vectors?

### Takeaway
In WavLM, HuBERT and wav2vec 2.0, pitch peaks in the first few layers (0 to 3). Speaker identity is strongest early (often layers 0 to 4; WavLM-Large layer 2 gives 4.04 percent speaker EER against 13.50 at the final layer). Speaking rate peaks deep. Emotion is readable at nearly every depth. Within-speaker fatigue was readable only from wav2vec 2.0 layers 1 to 4. In the Whisper encoder the picture shifts later: speaking style peaks in the top third (layer 24 of 32 in large-v2, 83 percent), and dysarthria peaks in middle layers 13 to 15 of Whisper-Medium. Frame-level trajectory distances are well established for comparing speech: DTW in ZeroSpeech ABX, in lexicon learning, in accent and intelligibility distance, and in dysarthria reference scores. Frame-to-frame speed and next-frame prediction are used in deepfake detection. None of these frame-level methods has been applied to deception or to one speaker's paralinguistic state over time.

### Cited Findings
**WavLM, HuBERT, wav2vec 2.0 layers (pooled probes)**
- Eleven SSL models probed on TextrolSpeech (1,327 speakers) with an MLP on frame-averaged layer outputs. Selected layer and test accuracy:
  - Pitch: layer 0 to 3 in every model (for example WavLM-Base-Plus layer 0, 94.0).
  - Speaker: layer 0 to 4 in most models (WavLM-Large layer 3, 99.5). Wav2vec 2.0-Large peaks at layer 19 (96.5).
  - Tempo (speaking rate): deep layers (WavLM-Large 20, HuBERT-XLarge 48).
  - Energy: mostly shallow, but model-dependent and the weakest attribute (67 to 75).
  - Emotion: WavLM-Large layer 10 (94.0), HuBERT-Large 13 (92.0). The emotion curves are "relatively stable from the initial to the final layers".
  
  Larger models "unexpectedly recover speaker-discriminative information in their deep layers"., Verified (full text: Table 1, sections 3.2 to 4.3), [arXiv 2501.05310](https://arxiv.org/abs/2501.05310)
- In that dataset, emotion labels come from the five acted emotional corpora (16 percent of the data), while LibriTTS and VCTK are all labelled "Neutral"., Verified (full text: section 3.2), [arXiv 2501.05310](https://arxiv.org/abs/2501.05310)
- Over pre-training checkpoints of HuBERT-Base and wav2vec 2.0-Base, F0, speaker-relative pitch, lexical stress and phone boundaries are "decodable from the earliest checkpoints and barely shift across layers". Phoneme identity is built during pre-training and moves to upper-middle layers., Verified (abstract only), [arXiv 2611.11249](https://arxiv.org/abs/2611.11249)
- Speaker world model: WavLM-Large layer 2 gives 4.04 percent speaker EER, the final layer 13.50 percent., Verified (abstract only), [arXiv 2612.39660](https://arxiv.org/abs/2612.39660)
- Vocal fatigue within one speaker: with recording normalisation, wav2vec 2.0 "Layers 1-4 performed well, with a steep decline in performance after layer 5". Without normalisation, the layer effect "was barely reflected"., Verified (full text: section 5.4), [arXiv 2204.03428](https://arxiv.org/abs/2204.03428)
- Dementia detection with wav2vec 2.0 (speaker-independent 5-fold CV): the "diagnostic signal peaks at the sixth transformer layer"., Verified (abstract only), [arXiv 2612.14296](https://arxiv.org/abs/2612.14296)
- An encoder-free audio LLM (Gemma-4-12B, 48 decoder layers, TIMIT) shows the same order: acoustics early, paralinguistic attributes early-to-middle, phone identity peaking around layer 11. In deep layers, phone and speaker identity decline while voicing, log-F0 and gender stay readable., Verified (abstract only), [arXiv 2611.20954](https://arxiv.org/abs/2611.20954)

**Whisper encoder layers**
- Whisper-large-v2, speaking style (Expresso, leave-one-speaker-out): layer 0, 50.0 percent; layer 15, 78.1; layer 24 (peak), 83.5; layer 31, 81.6. The paper defines the "late encoder" as layers 20 to 31. Audio LLMs with Whisper-derived encoders peak at about layer 20 to 22 (82 to 85 percent), then lose style in the decoder., Verified (full text: sections 4, 5.1 and 5.2, Appendix C Table 4), [arXiv 2609.00727](https://arxiv.org/abs/2609.00727)
- Whisper-Medium on dysarthric speech: "the mid-level encoder layers (13-15) emerge as most informative", and ASR fine-tuning changes this only modestly., Verified (abstract only), [arXiv 2510.04219](https://arxiv.org/abs/2510.04219)
- Whisper Tiny and Small, emotion: "intermediate layers often perform better" on the Persian ShEMO set., Verified (abstract only), [arXiv 2602.06000](https://arxiv.org/abs/2602.06000)
- A sparse autoencoder on Whisper's encoder finds features "spanning a hierarchy from phonetic to semantic representations". Steering works better for higher-level features., Verified (abstract only), [arXiv 2605.12225](https://arxiv.org/abs/2605.12225)
- Whisper-base encoder frames show the within-word circular trajectory (section 1 above). An untrained Whisper encoder does not., Verified (full text: section II), [arXiv 2610.16273](https://arxiv.org/abs/2610.16273)

**Frame-level trajectory methods (instead of pooled vectors)**
- DTW over frames:
  - ZeroSpeech ABX (angular or KL frame distance along the DTW path), Verified (full text), [arXiv 2210.15775](https://arxiv.org/abs/2210.15775)
  - Lexicon learning (DTW and graph clustering beat pooled vectors on NED, 5.2 against 6.7, at about 255 times the runtime), Verified (full text: Table 2), [arXiv 2510.09225](https://arxiv.org/abs/2510.09225)
  - L1 against L2 intelligibility (HuBERT layer 12 trajectories), Verified (full text), [doi 10.1121/10.0026358](https://doi.org/10.1121/10.0026358)
  - WACS, a reference-free alignment check. It is mean DTW cosine similarity between repeated tokens of the same word, minus that between tokens of different words, on MMS or XLSR layer 15. Scores ran from 0.02 (baseline aligner) to 0.19 to 0.21 (good aligners) across 85 FLEURS languages., Verified (full text: section 4.2, Appendix B, Table 1), [arXiv 2608.28508](https://arxiv.org/abs/2608.28508)
  - Keyword spotting with wav2vec2 and DTW works despite strong anisotropy, Verified (abstract only), [arXiv 2506.11096](https://arxiv.org/abs/2506.11096)
  - Dysarthria reference distances (NAD, ART-NAD, Telugu stroke study), Verified (abstract only), see section 3
- Frame-to-frame speed and prediction: TRACE (chord distance on the unit sphere, WavLM-Large layer 18) and the LSTM next-frame model on AntiDeepfake wav2vec2 frames (both in section 1). In dysarthria, wav2vec 2.0 time-wise pooling beat layer-wise pooling for imprecise consonants, harsh voice and monoloudness, while intelligibility was better captured layer-wise., Verified for the first two (full text), abstract only for the dysarthria study, [arXiv 2604.21628](https://arxiv.org/abs/2604.21628)
- The only Whisper-based deception study found used pooled final-layer states (covered in the earlier note)., See `foundation-models-llm.md` section 1.

### Inferences
- For a within-speaker state signal, the evidence points to two bands. Early WavLM or HuBERT layers (0 to 4) hold speaker, pitch and voice change. In the one direct within-speaker test (fatigue), only layers 1 to 4 worked. Whisper's late-middle layers (about 13 to 24) hold style. The Whisper final layer is usable for style but not the peak. The deepest WavLM layers are dominated by content and speaking rate. Reading both bands, and reporting each layer separately, is the safe design.
- Early layers are also where speaker identity is strongest. So a within-speaker deviation measured there is relative to that same speaker by construction. That is good for a personal baseline, but the method cannot then be validated on clips that pool many speakers without speaker-grouped splits.
- The emotion-probe results in pooled probing studies may partly reflect which corpus a clip came from (acted emotional sets against neutral audiobooks). The same corpus-identity risk applies to any AYL training mix of truthful and lying sources recorded differently. This is my inference from the dataset description, not a test the authors ran.
- Frame-level DTW is cheap to prototype on short answers. It is also the measure on which context and word effects are largest (section 2). DTW between a baseline and a test answer is only meaningful for the same words, ideally the same phrase.

### Gaps
- No layer-wise study of WavLM or Whisper on within-speaker state change other than fatigue (wav2vec 2.0) was found.
- No study compares DTW-to-own-baseline against pooled-vector distance for any paralinguistic state.
- Whisper layer results for emotion (ShEMO) and dysarthria were read only as abstracts, with no per-layer numbers.
- Per-layer numbers for the TRACE backbones were not read.

---

## Source list (read status)

| Source | ID | Read status |
|---|---|---|
| Straightening of natural speech, brain and WavLM | PMC13345124 | Full text: Results and Discussion passages |
| InsideSSL, entropy, curvature, invariance per layer | arXiv 2607.06392 | Full text: sections 1, 3.1 to 3.3 |
| Circular word trajectories, RoSeg | arXiv 2610.16273 | Full text: sections I, II-A to II-D, Table I |
| TRACE, training-free partial deepfake detection | arXiv 2604.01083 | Full text: sections 2 to 3.5; results from abstract |
| Trajectory dynamics in SSL latent space for deepfakes | arXiv 2608.13817 | Full text: sections I to V, Tables I and II |
| Lexicon learning limited by representations | arXiv 2510.09225 | Full text: sections 1 to 6, Tables 2 to 4 |
| Context-invariance ABX | arXiv 2210.15775 | Full text: sections 2, 3, 6, 7, Table 3 |
| WACS and PCMI alignment metrics | arXiv 2608.28508 | Full text: section 4, Appendix B, Table 1 |
| Asymmetric correspondence learning, word and style spaces | arXiv 2611.09313 | Full text: abstract, sections I, III-A, IV-B, V-A |
| Heard but not heeded, paralinguistics in Whisper and audio LLMs | arXiv 2609.00727 | Full text: sections 4 to 7, Appendices C and E |
| Perceptual similarity space, HuBERT DTW trajectories | JASA 2024, doi 10.1121/10.0026358 | Full text: sections II to V (regression tables not shown) |
| Speaker-specific attributes across 11 SSL models | arXiv 2501.05310 | Full text: Tables 1 and 2, sections 3 to 4.3 |
| Vocal fatigue with neural embeddings | arXiv 2204.03428 | Full text: sections 1 to 6 |
| Depression and speaker embeddings, longitudinal | PMC10333314 | Full text: Methods, Results, Dataset |
| Latent space of animal vocalisations (Sainburg et al.) | PMC7591061 | Full text: trajectory sections and Methods |
| Sleepiness corpus design | PMC8521834 | Index passage only |
| Baselining in deception interviews | PMID 38070326 | Abstract and discussion passage |
| Speaker world model; recurrence and entropy depression; Lyapunov psychosis; RQA emotion | arXiv 2612.39660, 2604.26242, 2604.26998, 2602.16273, 1811.04133 | Abstract only |
| Clinical within-person: personalised tracking, YouthDASS, InertiaMPDD, levodopa studies, mPower, mental effort, sleepiness HuBERT | PMC6961853, PMC13287071, arXiv 2611.16647, PMC12217330, PMC8901688, PMC7293295, PMC8007086, PMC13385221, PMC10435853, arXiv 2111.14684 | Abstract only |
| Reference-distance dysarthria: phonological subspace, ART-NAD, Telugu DTW, time against layer | arXiv 2604.10123, 2609.24046, PMID 43233007, arXiv 2604.21628 | Abstract only |
| Layer studies: checkpoints, Gemma encoder-free, Whisper dysarthria, Whisper SER, Whisper SAE, orthogonal subspaces, words in S3Ms, pronunciation variation, anisotropy and DTW | arXiv 2611.11249, 2611.20954, 2510.04219, 2602.06000, 2605.12225, 2506.10855, 2307.00162, 2011.12649, 2506.11096 | Abstract only |
| Songbird population dynamics; Goffinet et al. 2021; intoxicated speech (Bone et al.); within-statement baseline; embedded lies | PMC11261980; PMC8213406; PMC3872081; PMC8451647; arXiv 2501.07217 | Abstract only (PMC11261980, 2501.07217); title or cut-off abstract only (others) |

Searches run on 2026-12-30 in the Firecrawl research index: trajectory geometry and curvature in SSL speech representations; layer-wise analysis of wav2vec 2.0, HuBERT and WavLM; DTW between SSL embeddings for word repetitions; Parkinson's disease, SSL and within-speaker change; depression, longitudinal and personalised baselines; DTW and SSL for dysarthria; Whisper layer probing for prosody and emotion; intoxication, fatigue and sleepiness; within-speaker variability of repeated words; emotion change relative to a neutral reference; recurrence quantification of speech dynamics; cognitive load and stress with SSL; animal vocal latent trajectories; TRACE partial deepfake; levodopa ON and OFF speech; alcohol intoxication with SSL; deception with a within-subject baseline.
