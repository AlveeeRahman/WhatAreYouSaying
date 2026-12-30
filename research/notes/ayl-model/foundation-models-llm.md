# Machine deception detection with speech foundation models, ASR internals, transcripts and LLMs

Written 2026-12-30. Builds on the earlier notes `voice-deception.md` and `llm-attribution.md` (both read first) and does not repeat them. Those notes covered the classic speech-deception results (CSC, CXD, DSD, ComParE 2016), dataset access, human baselines, voice stress analysers, law, and LLM self-lying probes. This file adds the 2022 to 2026 foundation-model, transcript-LLM and shortcut evidence, and corrects a few points the earlier notes could only take from a page summary.

**Verification tags.** "VERIFIED (what was read)" means I read the passage or table in the primary source's full text through the Firecrawl research index or the publisher page. "ABSTRACT ONLY" means only the abstract was read. "UNVERIFIED (why)" means I could not check it. No number below was invented. Where a number came through an automated page summary, it says so.

**Two corrections to the earlier notes.**
- The Guo et al. benchmark (arXiv 2405.06995) audio-only numbers that the earlier notes had "via page summary" are now checked against the tables themselves (section 2). They hold, with more detail added.
- The speaker count of the Real-life Trial set (RLT) is disputed between sources: 56 speakers (original paper, as listed in SVC 2025 and DecepGPT Table 1), 58 subjects in a cleaned 108-clip subset (Guo et al. benchmark), and "only 33 speakers: one defendant supplies 32 clips, and 7 appear in both classes" (Sharma et al. 2026). All three VERIFIED as statements in those papers. They cannot all be right about the same thing. The 33-speaker count is the only one that comes with an explicit check of speaker identity. If it is right, every RLT result that is not split by speaker is inflated.

---

## 1. Has anyone fine-tuned or probed the Whisper encoder (or another speech foundation model) for deception, sincerity, stress or cognitive load?

### Takeaway
I still found **no study that fine-tunes the Whisper encoder for deception**. That is the gap the earlier notes reported, now checked again with several searches. The closest is one 2025 paper that uses **frozen Whisper-base final-layer states** as the audio features for a small deception classifier. It scored 60.9 to 68.0 percent on RLT and 60.4 to 62.2 percent on MU3D, under a split that was not speaker-independent. Whisper-encoder fine-tuning does exist for close neighbours: speaker confidence, emotion (including LoRA studies), L2 speaking assessment and deepfake detection. Deception work with self-supervised encoders uses wav2vec 2.0 or HuBERT, not Whisper. None of it shows audio-only results that transfer across datasets.

### Cited Findings
**Whisper encoder applied to deception (frozen features only)**
- Hidden in Plain Sight (Sehrawat et al. 2025) took acoustic features from "the final encoder hidden states of the Whisper-base model", then trained BiLSTM-attention and CNN heads on them. Audio-only results: RLT accuracy 68.04 (BiLSTM) and 60.88 (CNN). MU3D 62.19 and 60.42. They used "stratified 4-fold cross-validation across all three datasets", which is stratified by label and not grouped by speaker. VERIFIED (sections 3.3 and 4, Table 1), [arXiv 2506.09424](https://arxiv.org/abs/2506.09424)
- In the same paper, a zero-shot audio LLM (MERaLiON-AudioLLM, which has a Whisper encoder) scored 66.94 percent accuracy (F1 66.11) on RLT audio and 49.06 percent (F1 33.97) on MU3D. The authors say it "still lags behind the Whisper-based audio-only baselines". Qwen2-Audio is listed in the model table, but I saw no Qwen2-Audio number in the passages I read. VERIFIED (Table 1, section 5), [arXiv 2506.09424](https://arxiv.org/abs/2506.09424)
- A targeted web search (extended mode, 2026-12-30) for a fine-tuned Whisper encoder for lie or deception detection returned only deepfake work: fine-tuned Whisper for anti-spoofing ([arXiv 2601.20510](https://arxiv.org/abs/2601.20510)) and for spotting single synthesised words ([arXiv 2602.22658](https://arxiv.org/abs/2602.22658)). Both are ABSTRACT or search summary only. This is a negative search result, not proof that no such study exists.

**Other speech foundation models on deception (2022 to 2026)**
- DOLOS PECL (wav2vec 2.0 audio branch with adapters) is covered in the earlier notes: audio AUROC 52.5. Not repeated here.
- DecepGPT (2026) uses AffectGPT as its base multimodal LLM. The encoders stay frozen, LoRA is applied to the LLM, and the projectors are trained fully. Training ran for 200 epochs on one H100. In-domain accuracy was DOLOS 73.23, Bag-of-Lies 63.46 and MU3D 61.25 (full model, Table 6). Protocols were the official ones: 3-fold for Bag-of-Lies and DOLOS, 4-fold for MU3D. The passages I read do not say whether folds are subject-independent. In the passages I read, Table 2 lists audio-only (A) rows for the compared models, but I could not read the audio-only numbers themselves. VERIFIED (sections 4.1, 4.2 and Table 6). Audio-only rows are UNVERIFIED (table cut off in the index), [arXiv 2603.23916](https://arxiv.org/abs/2603.23916)
- A 2025 study fuses HuBERT (audio) and ViViT (video) with GPT-5 chain-of-thought prompting on DOLOS. It claims "fusion and CoT-based reasoning increase classification accuracy". ABSTRACT ONLY, and no numbers in the abstract, [Sensors 2025, PMC12526670](https://pmc.ncbi.nlm.nih.gov/articles/PMC12526670/)
- Older non-foundation audio work: a CNN-MLP on hybrid features reaches UA 63.7 percent on RLDD (the RLT set) and 62.4 percent on RODeCAR. ABSTRACT ONLY, [Sensors 2022, PMC8839638](https://pmc.ncbi.nlm.nih.gov/articles/PMC8839638/)

**Neighbouring tasks where the Whisper encoder has been used**
- Speaker confidence: Whisper-encoder embeddings fused with eGeMAPS and auxiliary stress and disfluency probabilities, plus uncertainty-aware pseudo-labelling. Macro-F1 0.751, "outperforming ... WavLM, HuBERT, and Wav2Vec 2.0". The authors say explicit prosodic features "provide necessary corrective signals which are otherwise lost in deep semantic representations". ABSTRACT ONLY, [arXiv 2605.12387](https://arxiv.org/abs/2605.12387). A companion paper (Whisper plus pitch, volume, rate, disfluency and stress, with co-attention) reports 75 percent accuracy. ABSTRACT ONLY, [arXiv 2606.16505](https://arxiv.org/abs/2606.16505)
- Voice stress and cognitive load: speaker embeddings added to BYOL-S features, trained on more than 100 speakers from 9 language groups and 5 stress types. The authors say individual differences in stress are large. No Whisper. ABSTRACT ONLY, [arXiv 2306.05915](https://arxiv.org/abs/2306.05915); and the five task-load datasets in [arXiv 2203.16637](https://arxiv.org/abs/2203.16637) (ABSTRACT ONLY).
- Stress under the Trier Social Stress Test (50 participants): detection "significantly above a mean baseline" from acoustic-prosodic features. ABSTRACT ONLY, [arXiv 2607.00986](https://arxiv.org/abs/2607.00986)
- L2 oral assessment: a light classifier on Whisper's intermediate and final states beats strong baselines, and Whisper "intrinsically encodes both ordinal proficiency patterns and semantic aspects". ABSTRACT ONLY, [arXiv 2510.16387](https://arxiv.org/abs/2510.16387)

### Inferences
- A study that fine-tunes the Whisper encoder for deception, with a speaker-grouped split and a cross-dataset test, would still be new as far as I can find. But the one frozen-Whisper deception result (68 percent on RLT) used a split that leaks speakers. Sharma et al. 2026 show that such leakage inflates RLT results (section 5). So that 68 percent cannot be used as a baseline to beat without re-running it speaker-grouped.
- The confidence-detection papers say Whisper embeddings lose some prosodic information. That fits the layer evidence in section 6, and it argues for keeping explicit prosodic features, or intermediate layers, next to any Whisper head.

### Gaps
- No Qwen2-Audio, SALMONN or Gemini audio-only deception number was found in a primary source. Qwen2-Audio is listed in Hidden in Plain Sight, but no result appeared in the passages I read.
- DecepGPT's audio-only rows and its fold design (subject-grouped or not) could not be read.
- No WavLM deception study was found. This matches the earlier notes.

---

## 2. What do the cross-domain benchmarks show? (Audio-only numbers from the tables)

### Takeaway
Read from the tables themselves: **audio-only models are 52 to 76 percent within a dataset and about 51 to 53 percent on average across datasets**. Hand-crafted prosody is the worst across datasets (50.80 percent average). The best cross-domain challenge result is 62.4 percent accuracy with F1 43.9. DecepGPT reports better cross-cultural numbers on its new T4-Deception set (57.69 percent average across cultures), but those are audio-visual and LLM-based, not audio-only.

### Cited Findings
**Guo et al., "Benchmarking Cross-Domain Audio-Visual Deception Detection" (arXiv 2405.06995, v3).** VERIFIED (Tables I to IV and the surrounding text, read in the full-text index), [arXiv 2405.06995](https://arxiv.org/abs/2405.06995)
- Protocol: "subject-independent five-fold cross-testing". RLT was filtered to 108 videos (54 truthful, 54 deceptive) from 58 subjects. Box of Lies was not used for training "due to concerns about its quality".
- Within-dataset audio-only accuracy (Table II):

| Audio input | RLT | Bag-of-Lies | MU3D | DOLOS | MDPE |
|---|---|---|---|---|---|
| openSMILE acoustic and prosodic, MLP | 66.82 | 50.49 | 55.31 | 58.96 | 50.47 |
| Mel spectrogram, ResNet18 | 75.78 | 55.69 | 56.45 | 60.06 | 52.99 |
| Mel, ResNet18 + KNN | 73.24 | 56.38 | 57.22 | 59.07 | 52.30 |
| Mel, ResNet18 + SVM | 73.25 | 56.88 | 58.04 | 60.11 | 52.69 |

  No within-dataset wav2vec row appeared in the passage I read.
- Single-source to single-target cross-dataset audio accuracy (Table III), average over all transfer pairs: acoustic-prosodic MLP 50.80, Mel ResNet18 52.88, Mel + KNN 52.24, Mel + SVM 53.24, wav2vec 52.87. The best visual model (DINOv2) averages 54.54. The authors write that "audio ... struggles more with domain shifts compared to visual modalities" and that transfer "is highly asymmetric".
- Individual audio cells that look high are not evidence of transfer. MU3D to DOLOS reaches 60.82 (acoustic-prosodic MLP) and 60.37 (Mel), and wav2vec MU3D to RLT reaches 63.55. Bag-of-Lies to Box of Lies reaches 66.34 (Mel ResNet18), but Box of Lies is 862 lies to 187 truths (82 percent lies), so accuracy there partly reflects class balance. That last point is my inference from the class counts.
- Multi-source to single-target averages by sampling strategy: Domain-by-Domain 53.66, Domain-Alternating 53.06, Domain-Simultaneous 52.30. These pool all features. "Visual-based models generally outperform audio-based models."
- Table I gives a per-dataset SNR: RLT 29.30 dB, Bag-of-Lies 22.63, Box of Lies 25.59, MU3D 37.07. The authors list "signal-to-noise ratios (SNRs), pitch dynamics, and background noise" as domain differences.

**SVC 2025 challenge (arXiv 2508.04129).** VERIFIED (sections 3 to 6, Table 2), [arXiv 2508.04129](https://arxiv.org/abs/2508.04129)
- Training sets were RLT, Bag-of-Lies and MU3D. Box of Lies was the evaluation set in Stage 1. Participants received only extracted features (OpenFace, affect features, Mel spectrograms), not raw audio.
- 21 teams. The top three by accuracy were 62.44 (F1 43.89), 60.43 (F1 56.99) and 58.93 (F1 45.33). Accuracy was the ranking metric, and scores were thresholded at 0.5.
- Inference: with Box of Lies at 82 percent lies, always predicting "deceptive" would score about 82 percent accuracy. So 62 percent accuracy sits below the majority-class rate, unless the Stage 2 test set is a different, balanced set. The paper text I read does not settle which set Stage 2 used. Flag as UNVERIFIED.

**DecepGPT and T4-Deception (arXiv 2603.23916, v4).** VERIFIED (sections 4.2, 4.5, 4.6, Tables 1, 5 and 6, Appendix 1 to 2), [arXiv 2603.23916](https://arxiv.org/abs/2603.23916)
- T4-Deception: 1,695 clips from the "To Tell the Truth" format in the U.S. (876), Germany (702), Vietnam (66) and Bulgaria (51). Labels are 1,130 deceptive and 565 truthful. Table 1 lists 1,695 subjects for 1,695 clips. It is the only multi-country deception set in this list.
- In-culture average accuracy 62.58 (U.S. 64.65, Germany 61.11). Average across the 12 cross-culture pairs 57.69 (e.g. U.S. to Germany 59.50). Classic baselines on T4: LieNet 50.66, FacialCueNet 52.3, PECL 54.44 average.
- Cross-dataset (train on two, test on the third): reported only as gains over PECL. Accuracy gains were +8.95 points (MU3D and Bag-of-Lies to DOLOS), +4.93 (DOLOS and MU3D to Bag-of-Lies) and +1.86 (DOLOS and Bag-of-Lies to MU3D). The absolute numbers were not in the passages I read.
- RLT: 87.82 percent accuracy (AFFAKT 86.70, PECL 71.00). The protocol is not stated in the passage, and RLT speaker leakage applies (section 5).
- By its authors' own estimate, the model relies on audio for 68.2 percent of Vietnamese clips and on video for 62.4 percent of U.S. clips. The Vietnamese subset has 66 clips.
- T4-Deception is 2:1 deceptive. An accuracy of 62.58 is therefore below the 66.7 percent majority-class rate. That is my arithmetic from Table 1. The paper reports F1 alongside, but I did not read the F1 values for Table 5.

**DOLOS and DecepBench.** These are covered in the earlier notes (audio AUROC 52.5, HuBERT 71.2 with an unclear split and an erratum). Not re-read.

### Inferences
- Across three independent benchmarks (Guo, SVC, DecepGPT), audio-only cross-dataset accuracy clusters at 51 to 55 percent. That fits a model that learned dataset-specific recording or speaker properties, not a general cue. A within-dataset model trained on RLT only (the plan's "beat 0.573 and 0.643") would need a cross-dataset test before any claim.
- RLT is the one dataset where audio-only within-dataset scores are high (75.78). It is also the dataset with the strongest known speaker and sex confounds (section 5). The high number is more likely confound than signal.

### Gaps
- Whether the Stage 2 SVC test set is Box of Lies or a held-out balanced set.
- DecepGPT's absolute cross-dataset numbers and its audio-only ablation.
- The wav2vec within-dataset row of the Guo et al. Table II.

---

## 3. How do LLMs and fine-tuned text models do on verbal deception, and do they generalise across datasets?

### Takeaway
**Inside one dataset, fine-tuned text models and few-shot LLMs reach about 55 to 92 percent. Across datasets, they fall to chance.** The 2026 meta-analysis of 3,653 models puts the pooled accuracy at 74.4 percent. It finds that LLMs are 1.2 points *worse* than statistical models, and models tested on a different dataset 0.38 logit points worse. FLAN-T5 trained on two deception domains and tested on a third scores 49 to 56 percent. On belief-based lies in true contexts (DeFaBel), BERT and four LLMs are all near chance, and the LLMs show a strong truth bias.

### Cited Findings
**Loconte et al. 2026, "A persistent accuracy ceiling in automated verbal deception detection".** VERIFIED (results text, Table 2 moderators, glossary, Table S5), [arXiv 2610.12118](https://arxiv.org/abs/2610.12118)
- 289 reports, 6,136 models, 3,653 meta-analysed within 97 datasets. Pooled accuracy 74.4 percent (95% CI 71.2 to 77.4), for balanced classes.
- Model category, against statistical learning models (predicted accuracy 79.9): Transformers β = 0.32 (83.4). LLMs β = -0.09 (78.7), which the authors call "-1.2 percentage points". Only 628 models (10.23 percent) were LLMs, and their reading is that "currently available LLMs are not optimized for deception detection tasks when used without additional adaptation".
- Evaluation, against within-dataset cross-validation (81.1): tested on a different dataset β = -0.38 (76.4). Only 23.96 percent of models (1,470) were tested on different data.
- Ground truth: "clear but not verifiable" (participant compliance) predicted 87.9 percent, "clear and verifiable" 82.2, "directly inferred" (e.g. from trial verdicts, as in RLT) 77.0. The authors: "lower-quality ground truth tends to inflate accuracy".
- Pooled machine accuracy converges with manual methods: CBCA and Reality Monitoring about 70 percent, cognitive approaches 71 percent. Hence the "ceiling of 70-75%".

**Loconte et al. 2023, "Verbal lie detection using Large Language Models" (Scientific Reports).** VERIFIED (Results, Tables 5 and 6, Methods), [Sci Rep 13, PMC10739834](https://pmc.ncbi.nlm.nih.gov/articles/PMC10739834/)
- FLAN-T5 fine-tuned. Within a dataset (10-fold, participant-exclusive splits for Opinion): base model Opinion 82.60, Memory (Hippocorpus-based) 80.61, Intention 71.52.
- Train on two datasets, test on the third: 49.40 to 55.67 percent ("significantly dropped to the chance level"). Opinion as target: 53.12 (small), 49.40 (base).
- Training on all three pooled and testing within them gives 79.31 (base). Mixing domains in training recovers within-domain accuracy, but not transfer to a new domain.

**Sehrawat et al. 2025, Hidden in Plain Sight.** VERIFIED (Tables 1, 3, 4, 6, 7 and Appendix I), [arXiv 2506.09424](https://arxiv.org/abs/2506.09424)
- RLT transcripts: fine-tuned RoBERTa 76.31. GPT-4o few-shot 79.55 (sim-pair examples). Fine-tuned Gemma-2-9B 75.21. Fine-tuned Llama-3.1-8B 69.63.
- MU3D: RoBERTa 67.92, fine-tuned Gemma 2 66.56, and LLM few-shot only 53.20 to 57.03.
- OpSpam (hotel reviews): fine-tuned Llama 3.1 92.25. The authors note a "data-origin confound" (paid Turkers versus scraped reviews).
- Zero-shot GPT-4o on RLT 67.63 percent. Reasoning before the label (CoT order) lowered Llama on RLT from 65.71 to 58.13, and label-only beat label-plus-reasoning in most settings.
- All under stratified 4-fold CV, so speakers are not held out, and no cross-dataset test was run.

**"What if Deception Cannot be Detected? A Cross-Linguistic Study on the Limits of Deception Detection from Text" (2025, DeFaBel corpora, Stuttgart IMS data link).** VERIFIED (section 5.3.2, Tables 13 and 14 extracts, Introduction), [arXiv 2505.13147](https://arxiv.org/abs/2505.13147). Authors not checked in this session.
- Belief-based deception (claims that contradict the writer's own belief, regardless of fact), in German and English. On DeFaBel: BERT 0.53 to 0.57 accuracy. Mistral-7B, Llama3-8B, Qwen-14B and GPT-4o-mini 0.43 to 0.55. Majority baseline 0.50 to 0.57.
- LLMs show "a pronounced bias wherein models tend to classify most instances as truthful". Llama3-8B recalled 0.03 to 0.05 of deceptive items. CoT prompting flips this to a deception bias. Scaling "does not yield notable gains".
- Semantically similar few-shot examples lift F1 to 0.75 or more on Deceptive Opinion and Open Domain. The authors read this as evidence of "dataset-level regularities".

**Other text and LLM work (abstract level)**
- UNIDECOR unifies English deception corpora and finds that "cross-domain generalization is challenging to achieve". ABSTRACT ONLY, [arXiv 2306.02827](https://arxiv.org/abs/2306.02827)
- In legal-domain benchmarks (7 datasets, 6 fine-tuned transformers, 7 LLMs, 4 prompting strategies), fine-tuned models win on large general-domain data, few-shot LLMs are "competitive in low-resource legal settings", and "Chain-of-Thought prompting often underperforms direct classification". ABSTRACT ONLY, [arXiv 2607.29066](https://arxiv.org/abs/2607.29066)
- Soft-domain transfer across 8 text datasets with BERT intermediate-layer concatenation improves accuracy. Jensen-Shannon distance between datasets "correlates moderately with transfer learning performance". ABSTRACT ONLY, [arXiv 2410.14814](https://arxiv.org/abs/2410.14814)
- On To Tell The Truth transcripts, an LLM bottleneck model matches human truth-detection performance from language cues only. ABSTRACT ONLY, no numbers, [arXiv 2311.07092](https://arxiv.org/abs/2311.07092)
- MIDA (multi-party social deception video): GPT-4o and 11 other multimodal LLMs "struggle to reliably distinguish truthful statements from deceptive ones". ABSTRACT ONLY, [arXiv 2511.16221](https://arxiv.org/abs/2511.16221)
- LLM self-lying probes (Liars' Bench, "Did you lie?" and others) are about the model's own lies, not human speech. They are covered in `llm-attribution.md` and are out of scope here.

### Inferences
- For step 4 of the plan (LLM reads the transcript), the evidence predicts the following. A zero-shot LLM on RLT transcripts gets about 52 to 68 percent, a few-shot one about 63 to 80 percent under leaky splits. Results will move with the prompt and with which examples are chosen. The LLM will carry a truth bias or, with CoT, a deception bias. A fair comparison needs fixed prompts, label-only output, speaker-grouped few-shot pools (no examples from the test speaker), and reporting of AUROC rather than accuracy.
- RLT ground truth comes from verdicts ("directly inferred" in Loconte's coding). That is a lower-quality label class than instructed lies.

### Gaps
- No LLM transcript study with a speaker-grouped split and a cross-dataset test on spoken deception data was found. Sharma et al. 2026 (section 5) is speaker-grouped but single-dataset.
- Author list for arXiv 2505.13147 not checked.

---

## 4. Has anyone used ASR model internals (hidden states, confidence, token entropy, disfluency transcription) as a deception signal?

### Takeaway
**Almost no one, and the one test found was negative.** The only direct uses I found are: (a) frozen Whisper encoder states as features (section 1, leaky split); (b) one 2026 study whose STT-derived "speech structure (rate/pauses/conf)" features scored AUC 0.490 alone under a speaker-independent split; (c) older work using ASR-derived pause and phone durations (earlier notes). I found no study that uses Whisper decoder token entropy, log-probability or attention as a lie signal. There is one known risk. Standard ASR transcript normalisation deletes fillers and punctuation, which removes pragmatic signal in a neighbouring task. ASR systems are also biased against disfluent speech.

### Cited Findings
- Sharma, Saran and Singla 2026, "Catching Lies Without Sending the Video". On-device STT produces a digest of about 250 features per RLT clip. These include transcript-level probabilities of emotion, age, gender and 33 intents, a deception-intent filter, fluency and rhythm measures, and prosody. Evaluation is leave-one-speaker-out over 121 clips. VERIFIED (sections 3 to 6, Tables 2 to 4), [arXiv 2606.22699](https://arxiv.org/abs/2606.22699)
  - Each feature group alone (AUC): STT metadata probabilities 0.700, visual 0.579, lexical psycholinguistic 0.564, speech analysis (fluency, grammar, rhythm) 0.551, deception-intent filter 0.518, **speech structure (rate, pauses, confidence) 0.490**, prosody (librosa) 0.448.
  - Full digest with gradient boosting: AUC 0.741. Dropping gender and age features gives 0.678, which the authors call their "bulletproof number".
  - Intents: deny, disagree and response lean deceptive, reminisce and anecdote lean truthful, |r| at most 0.28. "10 of 113 intents reach uncorrected p < 0.05 (vs. ~6 expected by chance), none survive multiple-comparison correction."
- ASR transcript normalisation (removing fillers and punctuation) "reduces Macro-F1 in all 15 neural model-corpus combinations" for dialogue-act classification on Switchboard, MRDA and SLUE-HVB. ABSTRACT ONLY, [arXiv 2610.22934](https://arxiv.org/abs/2610.22934)
- Fillers represented in contextual embeddings improve prediction of a speaker's stance and expressed confidence. ABSTRACT ONLY, [arXiv 2009.11340](https://arxiv.org/abs/2009.11340)
- Six leading ASR systems show "a consistent and statistically significant accuracy bias ... against disfluent speech". ABSTRACT ONLY, [arXiv 2405.06150](https://arxiv.org/abs/2405.06150)
- Whisper ASR is used as a front end in DecepBench (earlier notes) and in the text-dependency study in section 5 (Whisper large-v3 transcripts plus LaBSE embeddings). VERIFIED for the latter, [arXiv 2403.07767](https://arxiv.org/abs/2403.07767)
- Disfluency as a human-coded cue: "um" in TV personalities' truthful and deceptive statements (50 truthful, 61 deceptive), and pauses and hesitations framed through cognitive load. Both ABSTRACT ONLY (abstracts truncated in the index, no numbers seen), [PMC6818394](https://pmc.ncbi.nlm.nih.gov/articles/PMC6818394/); [doi 10.1177/00332941251352448](https://doi.org/10.1177/00332941251352448)
- Political-debate claims aligned to video (CLEF-2018 CheckThat!): "the use of the acoustic signal consistently helped". Labels are factuality, not the speaker's belief. ABSTRACT ONLY, [arXiv 1910.01990](https://arxiv.org/abs/1910.01990)

### Inferences
- Under the speaker-independent split, pause, rate and ASR-confidence features carry no signal on RLT (AUC 0.490). That is a direct prior for plan step 1, where the "cue model" is trained on synthetic pauses and pitch rises. The cue model can learn to detect pauses exactly, but there is no evidence yet that pauses separate lies from truths on real data.
- Using Whisper decoder entropy or token log-probability over a fixed transcript as a deception feature looks untested. It could be a small, new and falsifiable addition. Fillers must be preserved, which needs a verbatim or disfluency-aware transcription mode.

### Gaps
- Whether Whisper drops or normalises fillers by default was not checked against a primary source in this session (UNVERIFIED, general knowledge only).
- No study found that probes ASR confidence or entropy against deception labels.

---

## 5. What is known about shortcuts: sex, speaker identity, channel and words?

### Takeaway
**The headline RLT results can be explained by shortcuts.** A sex-only classifier rivals published systems (Mambreyan et al. 2022). Under leave-one-speaker-out, the well-known "75 percent" result drops, and part of what remains is a demographic confound (Sharma et al. 2026). In a neighbouring task, a HuBERT cognitive-load model falls from 0.74 to 0.52 once lexical overlap between splits is removed (Pešán et al. 2024). In speech deepfake detection, the same field the AADD recipe comes from, the delivered association of non-speech sets the direction of the detector's dependence on it, and development sets cannot reveal it (2026).

### Cited Findings
**Sex**
- Mambreyan, Punskaya and Gunes, "Dataset Bias in Deception Detection", ICPR 2022. A classifier trained to predict sex was used as a deception proxy (female = lie, male = truth). The authors say it performs comparably to state-of-the-art papers. Bag-of-Lies is "similarly sex-biased", and recent techniques do "no better than chance on an unbiased dataset". Numbers reported via the repository page summary: 64.6 percent and 59.3 percent AUC for the sex-only classifier on IDT features, against 57.4 percent accuracy and 69.3 percent AUC for a classifier trained on truth labels. The summary did not say which condition each value belongs to. UNVERIFIED in detail (repository abstract via automated page summary, PDF not read), [Cambridge repository](https://www.repository.cam.ac.uk/items/b5955237-f760-449f-b8af-bdf02dede5ca/full), DOI 10.17863/CAM.85707
- Sharma et al. 2026: "A few female defendants dominate the deceptive class, so the model's gender and age reads correlate with the label." Removing those features lowers AUC from 0.741 to 0.678. VERIFIED (section 6), [arXiv 2606.22699](https://arxiv.org/abs/2606.22699)
- The Guo et al. Table I marks RLT and Bag-of-Lies as having "gender bias", Box of Lies as 6 male and 20 female, and Bag-of-Lies as "100% Indian". VERIFIED, [arXiv 2405.06995](https://arxiv.org/abs/2405.06995)

**Speaker identity**
- Sharma et al. 2026: RLT has "only 33 speakers: one defendant supplies 32 clips, and 7 appear in both classes". Under leave-one-video-out, their features reach 0.752 to 0.777 AUC (matching the original 0.752). Under leave-one-speaker-out they reach 0.741. The authors also state the original 75.2 percent came "from a single best decision-tree cell; a random forest scored only 50.4%". Their honest speaker-independent accuracy is "~65–70%". VERIFIED (sections 2, 3, 5, 8, Tables 2 and 3), [arXiv 2606.22699](https://arxiv.org/abs/2606.22699)
- Neighbouring task: in depression detection from speech, speaker overlap "significantly boosts performance" and accuracy drops on unseen speakers. Covered in the earlier notes (ABSTRACT ONLY), arXiv 2604.14354.

**Words (text dependency)**
- Pešán et al. 2024 (Brno). The CLSE cognitive-load set has 81 distinct sentences. Labels follow from sentence identity alone: cluster-majority test UAR 0.57 on the original split and 0.33 (chance) on fixed splits. ComParE-2014 i-vector test 0.64 to 0.51. **HuBERT-large test 0.74 to 0.52.** On IEMOCAP, Whisper-ASR transcripts alone give UAR 0.61, against 0.67 to 0.71 for speech models. The authors: HuBERT "might inadvertently focus on lexical characteristics". VERIFIED (sections IV to VII, Tables I to IV), [arXiv 2403.07767](https://arxiv.org/abs/2403.07767)
- Lexical content alone beats acoustic-only on MELD emotion (WF1 51.5 vs 49.3). ABSTRACT ONLY, [arXiv 2509.05634](https://arxiv.org/abs/2509.05634)
- Audio LLMs follow language-implied answers when transcript and speaking style conflict (VoxParadox, 2,000 synthetic mismatch items over 10 paralinguistic tasks). Even when cues are in the audio tokens, "the language model frequently ignores them". ABSTRACT ONLY, [arXiv 2605.27772](https://arxiv.org/abs/2605.27772)

**Channel and non-speech**
- Speech deepfake detection: a self-supervised detector was retrained on ASVspoof 2019 LA with the boundary non-speech association kept, removed or reversed, over five seeds. "The delivered association sets the direction of the detector's dependency on the cue", while "development sets sharing the training delivery fail to distinguish oppositely biased models". The authors conclude generalisation "should also be tested under active intervention". ABSTRACT ONLY, [arXiv 2612.15342](https://arxiv.org/abs/2612.15342)
- RLT, Bag-of-Lies, Box of Lies and MU3D differ in mean SNR (22.6 to 37.1 dB) and background noise (Guo et al. Table I, VERIFIED above). RLT truthful clips partly come from a different source (Innocence Project exonerees; earlier notes).
- The end-of-turn encoder study found that apparent prosody value in activity and voice-quality cues was a speaker-identity shortcut. A time-shift control "removes almost all of it". VERIFIED (section III-C), [arXiv 2611.02602](https://arxiv.org/abs/2611.02602)

**Other**
- The DecepGPT authors themselves say small datasets lead to "shortcut learning". Their DMC regulariser targets unimodal shortcuts. VERIFIED (abstract and section 3.4), [arXiv 2603.23916](https://arxiv.org/abs/2603.23916)

### Inferences
- Any RLT lie model in the plan (step 2) should report at least three numbers: (i) leave-one-speaker-out AUROC, (ii) AUROC of a sex-only and a speaker-embedding-only baseline under the same split, (iii) AUROC on background-only or speech-erased audio. The deepfake result says passive checks are not enough. Adding a known shortcut, for example a hum on truthful clips only, to a training copy and confirming that the audit finds it is the matching active test. That is the AADD-style intervention the plan already names.
- With 33 speakers (if that count is right), leave-one-speaker-out has 33 folds and a few speakers dominate. A 95 percent bootstrap interval should be resampled by speaker, not by clip.

### Gaps
- The Mambreyan et al. PDF was not read. Its exact numbers per dataset and feature set remain UNVERIFIED.
- The RLT speaker count (33 vs 56 vs 58) needs checking against the clip metadata.

---

## 6. In neighbouring tasks, which Whisper or WavLM layers carry prosody versus words, and how should one fine-tune on hundreds of clips?

### Takeaway
**Prosody lives in the early and middle layers and is stripped by the final layer. Words dominate deep ASR layers.** For a few hundred clips, the evidence favours frozen encoders with a weighted sum of layers, or LoRA, over full fine-tuning. A controlled 2026 SER benchmark found that frozen Whisper-small beat WavLM across corpora, and that fine-tuning cost 50 to 150 times more compute with no gain.

### Cited Findings
**Where prosody sits**
- Streaming Zipformer ASR encoder: median R² for reconstructing prosody is 0.33 to 0.40 on filterbanks, **0.48 to 0.53 at early and middle stacks, and 0.09 to 0.20 at the final layer**. A broadband-energy control stays at 0.71 to 1.00, so the final-layer drop is "a genuine loss of prosodic detail, not a probe artefact". On **Whisper**, the added value of explicit prosody "starts at +0.040 on the input and falls by an order of magnitude to +0.0035 within a few layers". wav2vec2 shows the same redundancy without ever being trained on words. VERIFIED (sections II-C to III-D, Tables II and IV), [arXiv 2611.02602](https://arxiv.org/abs/2611.02602)
- Suprasegmentals (Mandarin tone, English lexical stress, phrasal accents) are "strongest in the middle third of the network" in wav2vec 2.0. HuBERT and WavLM are similar but differ in later layers. Fine-tuning for ASR strengthens later layers for lexically contrastive features. ABSTRACT ONLY, [arXiv 2408.13678](https://arxiv.org/abs/2408.13678)
- In Whisper Tiny and Small for SER, "intermediate layers often perform better" (Persian ShEMO). ABSTRACT ONLY, [arXiv 2602.06000](https://arxiv.org/abs/2602.06000)
- In audio LLMs, "paralinguistic cues can degrade in deeper encoder layers and at the encoder–LLM interface" (VoxParadox). Selective-layer fine-tuning of paralinguistic layers "even surpass[es] ... all-layer fine-tuning" (PE-FT). ABSTRACT ONLY, [arXiv 2605.27772](https://arxiv.org/abs/2605.27772); [arXiv 2603.11947](https://arxiv.org/abs/2603.11947)
- In large audio LLMs, subtle emotion is "partially preserved in their hidden states despite weak downstream utilization". ABSTRACT ONLY, [arXiv 2612.21820](https://arxiv.org/abs/2612.21820)
- A layer-wise study of Whisper, Seamless, wav2vec, HuBERT and Qwen2-Audio on Dynamic-SUPERB paralinguistic tasks finds that "zero-shot performance correlates with better-learned representations". ABSTRACT ONLY, [arXiv 2410.12948](https://arxiv.org/abs/2410.12948)

**Small-data fine-tuning**
- Cross-lingual SER benchmark with 8 corpora, 5 languages and 11,282 clips. Frozen **Whisper-small reaches 70.05 percent UAR** in leave-one-language-out, against WavLM-base+ 62.30 (Holm-corrected p = 0.023) and XLS-R 66.42 (difference not reliable). "Fine-tuning needs 50 to 150 times more training time without improving on frozen probes." Corpus effects, not language, dominate the cross-domain loss. ABSTRACT ONLY, [arXiv 2612.10494](https://arxiv.org/abs/2612.10494)
- PEFT-SER: LoRA beats adapter tuning and prompt tuning on four SER testbeds, "while enhancing fairness". ABSTRACT ONLY, [arXiv 2306.05350](https://arxiv.org/abs/2306.05350)
- LoRA inside the Whisper encoder for SER shows "delayed specialization", keeping general features in early layers before task information consolidates late. ABSTRACT ONLY, [arXiv 2509.08454](https://arxiv.org/abs/2509.08454)
- Automatic Whisper encoder layer selection (Gumbel-BEARD) lets 10 h of labelled data match a 133 h supervised baseline for child ASR. This shows layer selection matters in low-resource adaptation, though the task is ASR, not paralinguistics. ABSTRACT ONLY, [arXiv 2606.11429](https://arxiv.org/abs/2606.11429)
- DecepGPT trains on hundreds to about 1,700 clips with frozen encoders, LoRA on the LLM and 200 epochs. VERIFIED (section 4.1), [arXiv 2603.23916](https://arxiv.org/abs/2603.23916)
- Unstable small-sample deception results (Bag-of-Lies 68.1 test vs 47.3 validation) are covered in the earlier notes.

### Inferences
- For a Whisper-small lie head trained on 121 RLT clips (plan step 2), the safest design is: encoder frozen; a learned weighted sum over all encoder layers, or a probe per layer; at most LoRA of small rank on the middle layers; and a per-layer report. The layer evidence predicts that a cue model built on pauses and pitch rises (plan step 1) will read best from early-to-middle layers. If the lie head draws mostly on final layers, that would point to words rather than prosody, which can be checked against the Pešán-style text baseline.
- An AADD-style recipe that fully fine-tunes the encoder fits deepfake data with thousands of clips. On 121 clips, full fine-tuning is likely to memorise speakers (inference from sections 5 and 6, not a tested result).

### Gaps
- No layer-wise study of Whisper on deception specifically.
- Numbers for the layer-wise SER and VoxParadox studies were not read beyond their abstracts.
- No study found that compares full fine-tuning, LoRA and frozen probes on a paralinguistic set of about 100 to 300 clips with speaker-grouped splits.

---

## Source list (read status)

| Source | ID | Read status |
|---|---|---|
| Guo et al., Benchmarking cross-domain AV deception | arXiv 2405.06995 | VERIFIED: Tables I to IV and surrounding text |
| Lin, Guo et al., SVC 2025 challenge | arXiv 2508.04129 | VERIFIED: sections 3 to 6, Table 2 |
| DecepGPT / T4-Deception | arXiv 2603.23916 v4 | VERIFIED: sections 3.4 to 4.7, Tables 1, 6 to 8, Appendices 1 and 2. Table 2 cut off |
| Sharma, Saran, Singla, Catching Lies Without Sending the Video | arXiv 2606.22699 | VERIFIED: sections 1 to 9, Tables 2 to 5 |
| Sehrawat et al., Hidden in Plain Sight | arXiv 2506.09424 | VERIFIED: sections 3.3 to 5.4, Tables 1 to 7, Appendices A, D, H, I, J |
| Loconte et al. 2026, accuracy ceiling | arXiv 2610.12118 | VERIFIED: results, Table 2, Tables S4 and S5, glossary |
| Loconte et al. 2023, FLAN-T5 verbal lie detection | Sci Rep, PMC10739834 | VERIFIED: Results, Tables 5 and 6, Methods |
| DeFaBel, What if deception cannot be detected | arXiv 2505.13147 v3 | VERIFIED: section 5.3.2, appendix Tables 13 and 14 extracts |
| Pešán et al., Beyond the Labels | arXiv 2403.07767 v2 | VERIFIED: sections II to VII, Tables I to IV |
| Sharon, Hacioglu, Stolcke, How much prosody does your ASR encoder know | arXiv 2611.02602 | VERIFIED: sections I to III-D, Tables II and IV |
| Mambreyan, Punskaya, Gunes 2022, Dataset bias | ICPR 2022, DOI 10.17863/CAM.85707 | repository abstract via page summary only |
| Whisper confidence detection (two papers) | arXiv 2605.12387, 2606.16505 | ABSTRACT ONLY |
| SER and layer studies | arXiv 2612.10494, 2306.05350, 2509.08454, 2602.06000, 2408.13678, 2410.12948, 2605.27772, 2603.11947, 2612.21820, 2606.11429, 2509.05634 | ABSTRACT ONLY |
| Stress and cognitive load | arXiv 2306.05915, 2203.16637, 2607.00986 | ABSTRACT ONLY |
| Shortcut in deepfake detection | arXiv 2612.15342 | ABSTRACT ONLY |
| Transcript normalisation, fillers, ASR disfluency bias | arXiv 2610.22934, 2009.11340, 2405.06150 | ABSTRACT ONLY |
| Other text deception | arXiv 2306.02827, 2607.29066, 2410.14814, 2311.07092, 2511.16221 | ABSTRACT ONLY |
| HuBERT plus GPT-5 on DOLOS; hybrid CNN-MLP on RLDD | PMC12526670; PMC8839638 | ABSTRACT ONLY |

Searches run on 2026-12-30: Firecrawl research index ("Whisper encoder deception detection speech"; "large language model deception detection transcripts cross-dataset generalization"; "WavLM HuBERT self-supervised features stress cognitive load detection speech"; "audio language model Qwen2-Audio deception lie detection speech benchmark"; "layer-wise Whisper encoder paralinguistic emotion probing fine-tuning small dataset LoRA"; "filled pauses disfluency automatic speech recognition transcript deception detection"). Web search ("Mambreyan ... Dataset bias in deception detection"; "fine-tuned Whisper encoder deception detection lie speech 2025 OR 2026", extended mode).
