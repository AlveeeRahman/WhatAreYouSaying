# Detecting invented words in Whisper-style ASR: literature check

Date of search: 2026-12-27. Scope: methods that detect hallucinated (invented) words or segments in encoder-decoder ASR, favouring 2024 to 2026. Stage: literature review only. No code was run and nothing was installed.

## 0. Bottom line

1. No published method was found that detects invented words at the word level in Whisper and is compared against plain token surprisal or entropy. Almost all Whisper hallucination detectors work at the utterance level [R1, R2, R3, R4, R5]. The only token-level Whisper detector found (a cross-attention "backward jump" rule) was built for a narrow case, the end of truncated streaming chunks [R9]. This gap is a finding of the search, not proof that no such work exists.
2. The strongest reference-free Whisper result is a probe on middle decoder layers (utterance level, Whisper large-v3, ROC AUC 85.0 and F1 62.1 on the HALAS test split) [R1]. A late fusion of text features and that probe reached ROC AUC 90.0 and F1 68.3, but the fusion needs the reference text [R1].
3. Attention features beat mean token entropy and perplexity only under some conditions: in-domain, cleaner speech, stronger model, rare hallucinations. On noisy out-of-domain speech, entropy and perplexity won for one of the two models tested [R4]. This matches the tool's result that entropy (0.940) is a hard baseline to beat.
4. One idea runs through several papers: audio that causes a word is not the same as audio that supports it. Non-speech audio itself triggers stock phrases [R6, R7], and noise bursts can push the decoder to emit text. So a leave-one-out rise for the audio measures dependence, not grounding. The most promising next tests ask where the word looks and whether speech is there, not only whether the audio matters.
5. HALAS is the only public benchmark found with span-level (character offset) labels for hallucinations on real speech [R2, R25]. Its Hugging Face copy is not gated, but its licence field reads "unknown" [R26].

## 1. Methods (Question 1)

Access codes: WB = white box (weights, activations or attention), LP = token log-probabilities only, BB = black box (text output only), REF = needs the reference transcript.

| Ref | Method | Granularity | Signal | Access | Models | Data | Reported result | Code, licence | Failure modes |
|---|---|---|---|---|---|---|---|---|---|
| R1 | Jasinski et al., Interspeech 2026 | Utterance | Text metrics (XGBoost), LLM judge, BLSTM on decoder states, late fusion | WB for probe, REF for text and LLM | Whisper large-v3 | HALAS | Probe on HALAS test: AUC 85.0, F1 62.1. CV grid-search table: AUC up to 87.6, F1 65.5. Fusion: AUC 90.0, F1 68.3. Whisper's own avg log-prob, compression ratio and no-speech prob in a logistic regression: F1 23.6. Reference-free text features: F1 37.7 [R1] | LLM prompts repo given [R1], licence UNVERIFIED | 12% of hallucinations missed by all three detectors were "almost exclusively single-word function-word insertions". All detectors degrade on single-word hallucinations [R1] |
| R2 | Baranski et al., HALAS, Interspeech 2026 | Utterance detection, span labels | Proxy text metrics, decoder-embedding probe (EOS state of layer 21, then layers 2, 13, 23) | WB for probe, REF for metrics | 7 ASR models incl. Whisper large-v2, large-v3, large-v3-turbo | Earnings-22 segments | Proxy metrics AUC 0.7 to 0.8. Perplexity and length ratio AUC at most 0.62. Probe F1 53.1 (one layer), 56.1 (three layers). Cross-model XGBoost mean AUC 0.829 (own), 0.828 (other models), 0.835 (all) [R2] | See section 4 | Hallucinations are "often fluent and concise", so simple heuristics fail. Hallucinations also occur on almost correct transcripts [R2] |
| R3 | Glazer et al., 2025 | Utterance | Linear probe on decoder residual stream at the end token | WB | Whisper large-v3, Qwen2-Audio | LibriSpeech, Common Voice | 93.4% accuracy at layer 22 (zero WER vs high WER), 88.1% on Common Voice. Speech vs non-speech: 100% at layers 10 to 28. Repetition: patching cross-attention at layer 23 fixed 76% of cases, head 13 of layer 18 alone cut repetition by 78.1% [R3] | UNVERIFIED | Task is easy by design (zero WER vs highest WER). The text gives 150 plus 200 samples but calls it a 400-sample set, so the counts as printed do not add up [R3] |
| R4 | Waldendorf et al., Findings of ACL 2026 | Utterance | AudioRatio (Lookback-style), AudioConsistency, AudioEntropy, TextEntropy per head, averaged over steps, logistic regression | WB | Qwen-2-Audio, Voxtral-3B (speech LLMs, not Whisper) | VoxPopuli, CALLHOME, Fleurs | Voxtral-3B VoxPopuli: PR-AUC 0.67 vs 0.44 for mean entropy (+0.23). Qwen-2-Audio VoxPopuli: 0.58 vs 0.49. About 100 heads is enough [R4] | UNVERIFIED | Qwen-2-Audio on CALLHOME: F1 0.45 vs 0.58 for perplexity and mean entropy. Does not transfer from ASR to translation. Labels are automatic (precision 0.979, recall 0.443) [R4] |
| R5 | Aparin et al., 2026 | Input (non-speech clip) | Linear probe on encoder activations and on sparse autoencoder latents, then steering | WB | Whisper small, large-v3 | Non-speech sets (UrbanSound8K, WHAM!, FSD50K and others) | Separability rises with encoder depth (AUC values shown only in figures, not read). Steering cut hallucination rate from 72.63% to 14.11% (small) and 86.88% to 27.33% (large-v3) [R5] | UNVERIFIED | Non-speech only. The text says both "50 to 100" and "10 to 25" SAE features suffice [R5] |
| R6 | Baranski et al., ICASSP 2025, "Bag of Hallucinations" | Phrase or segment | String match against a list of stock phrases from non-speech inference, plus de-looping, optional forced alignment | BB (plus audio for alignment) | Whisper | Speech mixed with non-speech | WER 104.8 (no processing) to 17.1 (de-loop plus list), 8.0 (Silero VAD), 6.5 (VAD plus de-loop plus list) on one condition [R6] | CSV lists, MIT licence [R27] | Common words such as "the", "so", "thank you" are filtered out of the list, so single function-word insertions are not caught. Authors: none of the approaches is a complete solution [R6] |
| R7 | Wang et al., Calm-Whisper, Interspeech 2025 | Utterance (any output on non-speech counts) | Mask or fine-tune 3 decoder self-attention heads (#1, #6, #11 in every layer) | WB | Whisper large-v3 | UrbanSound8K, LibriSpeech | Hallucination rate 99.97% to 24.10% (masking 3 heads), 15.51% after 5-epoch head fine-tune, WER 2.12/4.07 to 2.19/4.13 [R7] | UNVERIFIED | Mitigation, not detection. Heads found only for large-v3. Masking pairs of heads interacts in non-additive ways [R7] |
| R8 | Balaji Shankar et al., AURA, 2026 | Token-level gate (mitigation) | Cross-attention max-prob, normalised entropy, argmax shift per head, per decoding step | WB | Whisper sizes up to large-v3 | Non-speech, MyST, TED-LIUM 3, FluencyBank | Hallucination rate 89.18% to 1.94% on non-speech. Removing the entropy feature at decode time costs +1.7 WER on large-v3, the largest of the three [R8] | Repo exists, no licence file [R28] | Features were not evaluated as a stand-alone detector [R8] |
| R9 | Lee et al., NPUsper, 2026 | Token | Backward shift of the peak in head-averaged last-layer cross-attention between consecutive content tokens, punctuation and sub-word tokens skipped | WB | Whisper base, small, medium | 250 LibriSpeech samples (ablation) | Without padding, hallucination rate 34.4% to 0.0% with 9.9% unwanted stops (base). Small 24.0% to 2.0%, medium 36.4% to 6.8% [R9] | Repo exists, no licence file [R29] | Built for truncated streaming chunks. Punctuation and sub-word tokens are unreliable anchors [R9] |
| R10 | Ahn et al., Whisper-CD, 2026 | Token (decoding) | Contrast clean logits with logits under silence, Gaussian noise (10 dB SNR) and a 7 s time shift, joined by log-sum-exp | WB or LP with re-run | Whisper large-v3, large-v3-turbo | CORAAL, VoxPopuli, Earnings-22, TED-LIUM, REV-16 | Large-v3 CORAAL WER 208.76 to 45.77. Turbo 38.75 to 14.43. Conditioning on previous text raised large-v3 WER by over 190 points (CORAAL) and over 500 points (Earnings-22) [R10] | UNVERIFIED | Mitigation, not detection. No single negative wins everywhere (silence alone hurt TED-LIUM) [R10] |
| R11 | Atwany et al., Findings of ACL 2025 | Utterance | GPT-4o-mini classifies hypothesis vs reference | BB, REF | 20 ASR models (per [R11] intro, search summary) | Several domain sets | Human-human agreement 0.71, human-GPT 0.60, human-heuristic 0.00 [R11] | UNVERIFIED | Needs the reference [R11]. Reproduced by R1 at F1 about 41 [R1] |
| R12 | Koudounas et al., SHALLOW, 2025 | Utterance and corpus metrics | Lexical, phonetic, morphological, semantic scores vs reference | BB, REF | 12 systems | 10 corpora | Spearman rho at least 0.70 with WER below 30 to 40% WER, falling as WER rises [R12] | Code and 1,050 synthetic pairs released (link not read), licence UNVERIFIED | Evaluation framework, not a detector [R1, R12] |
| R13 | Frieske and Shi, 2024 | Model and utterance | Perturbation (noise injection) to measure susceptibility, semantic similarity to reference plus fluency | BB, REF | Not read | Not read | Abstract only: separates hallucinatory from non-hallucinatory models with similar WER [R13] | UNVERIFIED | Abstract only |
| R14 | Koenecke et al., Careless Whisper, FAccT 2024 | Phrase or sentence, manual | Human review, repeated runs | BB | Whisper API (2023) | AphasiaBank | About 1% of transcriptions had whole invented phrases, 38% of those carried explicit harms, more with longer non-vocal durations [R14] | UNVERIFIED | Manual. Runs differ, so hallucinations are not reproducible run to run [R14, search summary] |
| R15 | Aggarwal et al., C-Whisper, 2025 | Word (all errors, not only hallucinations) | Fine-tuned Whisper decoder outputs a confidence per word given audio and hypothesis | WB (second model) | Whisper tiny and large as verifier, hypotheses from Whisper large | 9 test sets | LibriSpeech clean AUC-ROC 0.922 vs 0.783 for min token probability. CHiME-6 0.898 vs 0.694 [R15] | UNVERIFIED | Needs training data and a second model pass [R15] |
| R16 | Laptev and Ginsburg, 2022 to 2023 | Word | Normalised Tsallis or Renyi entropy, aggregated per word | LP | Conformer CTC, RNN-T (not Whisper) | LibriSpeech | Up to 2x and 4x better than max probability at finding incorrect words [R16] | In NeMo (search summary) | Abstract only |
| R17 | Chuang et al., Lookback Lens, EMNLP 2024 (text LLM) | Span | Per-head ratio of attention on context vs on generated tokens, logistic regression | WB | LLaMA-2-7B-Chat | CNN/DM, NQ | Sliding-window transfer AUROC 66.1 vs 56.1 to 59.5 for hidden-state probes. Predefined-span test AUROC 91.2 [R17] | Repo exists, no licence file [R30] | Hidden-state probes overfit and transfer worse [R17] |

Other relevant work, read in part:
- Whisper has alignment heads that give word timings when teacher forced. Filtering heads by how concentrated they are improves alignment [R18].
- CrisperWhisper improves timestamps from DTW on cross-attention and claims to reduce hallucinations [R19].
- Whisper's encoder representation is "highly correlated to non-speech sounds", and a light tagger on the frozen encoder recognises audio events [R20].
- Whisper "may not understand the textual prompts in a human-expected way" [R21].
- Projecting decoder states away from a non-speech subspace cut average hallucination rate from 31.31% to 2.44% [R22].
- In speech-augmented LMs, hallucinations "arise from multi-head self-attention modules with an excessive attention bias towards textual tokens" (abstract only) [R23].

Whisper decoding facts that bear on the clinical cases [R24]:
- Fallback to a higher temperature happens when the compression ratio is above 2.4 or the average log-probability is below -1.0.
- The prompt for a window is fixed before the fallback loop runs. Every temperature, including 1.0, reuses the previous-text prompt.
- The prompt is reset only for the next window, and only when the final temperature is above 0.5.

So an invented sentence decoded at temperature 1.0 was still conditioned on source B. This fits the outside tester's finding that it leaned on B (about 7 nats), and fits the report that previous-text conditioning can raise WER by hundreds of points [R10].

## 2. What beat plain surprisal or entropy (Question 2)

- **Attention features over mean entropy and perplexity [R4].** They won on in-domain VoxPopuli, by up to +0.23 PR-AUC with Voxtral-3B. They lost on noisy out-of-domain CALLHOME for Qwen-2-Audio, where perplexity and entropy did better. The authors say uncertainty baselines are "notably stronger" on noisy conversational speech, and that attention features do best "for stronger models, cleaner data, and settings in which hallucinations are relatively rare". These results are utterance level and for speech LLMs.
- **Decoder-state probe over Whisper's heuristics [R1].** It beat Whisper's own heuristics (avg log-prob, compression ratio, no-speech prob: F1 23.6) and GPT-2 perplexity (AUC 66.0). It was not compared with per-token Whisper entropy.
- **Fine-tuned Whisper verifier over minimum token probability [R15].** It beat minimum token probability on word-level error detection on every test set. The cost is a trained second model, and the target is all word errors, not invented words.
- **Entropy over max probability [R16].** Entropy-based word confidence beat max probability for CTC and RNN-T models. This supports entropy as the stronger of the two plain baselines, which is also what the tool found.
- **Not compared with entropy:** Lookback Lens [R17] (compared with hidden-state probes and NLI) and the end-token probes [R2, R3] (compared with LLM judges and text metrics only).
- **Net:** no study found shows a signal beating token entropy for word-level invented-word detection in Whisper.

## 3. Candidate signals to test next on the dev split (Question 3)

Cost unit: one base pass means one encoder pass plus one teacher-forced decoder pass over a 30 s window, with attention maps and hidden states kept. "Decoder-only" means the encoder output is reused. All costs below are my estimates from the method descriptions, not measured.

Why audio leave-one-out may fail on invented words. These are hypotheses for the dev split, not findings:
- (a) Non-speech audio and bursts can cause hallucinations [R6, R7]. Replacing that audio can then raise surprisal, so an invented word can look "audio supported".
- (b) Spoken but predictable words (function words) also show small audio rises, which gives false positives.
- (c) Invented sentences are fluent, so each invented word is predicted by its invented neighbours. That alone could explain why source C wins for 144 of 167 invented words.

What follows from this: the signals worth testing are those that ask whether the audio a word depends on contains speech at the time the word claims, rather than whether the audio matters at all.

### Rank 1. Learned word-level combination of features the tool already computes
- **What:** grouped (by recording) logistic regression or small gradient-boosted trees. Inputs: surprisal, entropy, the three leave-one-out rises, Shapley values, pairwise interactions, and the 2-D pair (surprisal, audio rise). Add window-level context: fallback temperature, window avg log-prob, compression ratio, no-speech prob, position in window.
- **Cost:** zero extra passes.
- **Why it might work:** audio rise and surprisal fail in different places. A word that is both poorly predicted and weakly tied to audio is the invented pattern. Late fusion of complementary detectors gave the best Whisper result in [R1] (F1 62.1 to 68.3). Uncertainty and attention features win in different conditions [R4], so mixing them is the natural next step.
- **Fair baseline:** logistic regression on surprisal plus entropy together, not each alone.
- **Risks:** invented words are few and sit in few recordings (very few for base and small), so the model can overfit. Use grouped CV, report PR-AUC with recording-level bootstrap intervals, and consider training on large-v3 and testing transfer.

### Rank 2. Speech presence under the frames the word is attributed to
- **What:** for each word, take its frames from the alignment-head DTW span [R18, R19] or from the tool's 100 ms erasure map. Score speech presence there with an external neural VAD (as used in [R6]) or a frame-level linear probe on late encoder states. Late encoder layers separate clean from noisy speech at 90.0% [R3], and the encoder carries non-speech event information [R20]. Features are the attention- or erasure-weighted speech probability, and the share of the word's attribution that falls on non-speech frames.
- **Cost:** zero extra Whisper passes if the probe uses base-pass encoder states and existing attention or erasure maps. Plus one small VAD pass per recording if an external VAD is used.
- **Why it might work where audio leave-one-out failed:** it separates "caused by audio" from "grounded in speech". A word placed in an inserted pause or burst should point at non-speech frames, even when that audio changes its probability.
- **Risks:**
  - On a benchmark built by inserting pauses and noise, this feature may look better than it is, because labels and insertion positions are linked by construction. Check it on HALAS, where hallucinations occur on real speech and often on near-correct transcripts [R2].
  - It will not catch function-word insertions inside speech [R1].
  - Cross-attention in Whisper is less reliable on punctuation and sub-word tokens [R9].

### Rank 3. Attention-shape and Lookback-style ratio features, adapted to Whisper
- **What:** Whisper keeps audio in cross-attention and text in self-attention, so the speech-LLM AudioRatio [R4] does not carry over as a single softmax split. Use instead:
  - (a) Per cross-attention head and word: max-prob, normalised entropy and argmax shift [R8], correlation of consecutive attention vectors [R4], and a backward-jump flag on the last layer [R9].
  - (b) A prompt-lookback ratio per self-attention head: attention mass on source B tokens divided by mass on B plus C tokens. This is the direct Lookback Lens analogue [R17]. It targets the clinical pattern where B dominated, and the reported text bias in [R23].
  - (c) Features from heads already linked to failures: decoder self-attention heads #1, #6, #11 for non-speech in large-v3 [R7], and cross-attention head 13 of layer 18 for repetition [R3].
  - Then L1 logistic regression over about 100 heads, which generalised better than all heads in [R4].
- **Cost:** zero extra passes (attention from the base pass).
- **Why it might work:** it measures where the decoder looks, not only how much the audio changes the output. Hallucinated output showed attention collapsing to early frames and losing the diagonal in [R4], and a backward jump in [R9].
- **Risks:**
  - Evidence is utterance level [R4] or from narrow cases [R9]. Mitigation papers [R7, R8] did not test these features as detectors.
  - Head choice is model- and task-specific [R4].
  - Mixing heads can hide which signal works, so test each family on its own first.

### Rank 4. Word-level decoder hidden-state probe
- **What:** take middle decoder layers (about 13 to 24 in large-v3 [R1], layer 22 in [R3]) at each word's last sub-word token, plus step deltas. Reduce with PCA, then fit a regularised logistic regression.
- **Cost:** zero extra passes.
- **Why it might work:** the best reference-free Whisper detector so far is a decoder-state probe [R1]. The decoder residual separates speech from non-speech inputs [R3].
- **Risks:**
  - Evidence is utterance level. Max-pooling failed in [R1], which suggests a spread-out signal rather than a spike at a word.
  - Hidden-state probes overfit and transfer worse than attention-ratio features in [R17].
  - With about 167 positive words it needs strict grouped CV.

### Rank 5. Contrast and consistency tests (most expensive)
- **(a) Time-shift contrast:** re-score each word with the audio shifted by a few seconds, as in the Whisper-CD negative [R10]. A grounded word should lose probability. A prior-driven word should not care. Cost: one extra base pass per window.
- **(b) Head-masking contrast:** re-score with the three non-speech heads masked [R7] and measure each word's surprisal change. Cost: one decoder-only pass. Only large-v3 heads are published.
- **(c) Sampled-decode agreement:** draw N free-running samples at temperature above 0 and measure how often the word reappears at the same aligned time. Cost: N decoder runs per window plus alignment. No published Whisper word-level test of this was found. Careless Whisper saw hallucinations differ between runs, but reviewed them by hand [R14, search summary]. Prompt-driven invented text may be stable across samples, which would defeat this check in exactly the B-dominated cases.

### Evaluation notes for all candidates
- Report PR-AUC as well as AUROC. Invented words are rare, and AUROC can hide this.
- Use grouped CV by recording.
- Check each Whisper size separately.
- Re-test the winner on HALAS spans mapped to words, for Whisper large-v2, large-v3 and large-v3-turbo [R2].
- Make sure teacher-forced scoring uses the same prompt the window actually saw, including after a temperature fallback [R24].

## 4. Public benchmarks with word- or segment-level labels (Question 4)

- **HALAS [R2, R25, R26]:**
  - Contents: 3,611 Earnings-22 segments, with the outputs of 7 ASR models. Each output has an utterance-level label and span annotations (text plus letter span) tagged hallucination, looping or looping hallucination. Train has 2,866 files (33.6% hallucination rate) and test has 745 (22.6%). Cohen's kappa is 0.87 [R2].
  - Bias: the set is skewed towards hard segments on purpose, so its rates do not match real-world frequency [R2].
  - Access: the Hugging Face dataset reports gated false and private false [R26], so no sign-in or terms acceptance appears to be needed. The audio comes from the distil-whisper/earnings22 dataset, which is also not gated [R31].
  - Licence: the Hugging Face licence field is "unknown" [R26]. The README says the annotations "are intended to be distributed under the same license as the source dataset", states Earnings22 is CC BY-SA 4.0, and points to the HALAS repository for authoritative terms [R25]. Treat the licence as UNVERIFIED until the repository states it.
  - Mapping: HALAS "hallucination" fits the tool's "invented", and "looping" fits "looped". The tool's "copied" and "dropped" have no HALAS equivalent.
- **SHALLOW synthetic set [R12]:** 1,050 text-only hypothesis-reference pairs with category labels, generated with GPT-4o and reviewed by hand. There is no audio, so it cannot test audio grounding. Licence UNVERIFIED.
- **Bag of Hallucinations lists [R6, R27]:** CSV phrase lists under MIT licence. These are not labels on audio.
- **Waldendorf et al. human subset [R4]:** 1,950 annotated VoxPopuli dev examples, 142 hallucinated, utterance level. Release UNVERIFIED. CALLHOME is an LDC corpus (LDC97S42) [R4]. Access terms UNVERIFIED.
- **Non-speech sets used with "any output is a hallucination" [R5, R7, R8]:** utterance level only.
- **Excluded:** HalluAudio is a QA benchmark for audio-language models, not ASR word labels [R32].

## 5. Search log

All searches were run on 2026-12-27 with the built-in web search. Papers were then read through the Firecrawl research index (full-text passages) and through arXiv, GitHub API and Hugging Face API pages. Queries were generic. In order:

1. Whisper hallucination detection word level speech recognition 2025
2. Calm-Whisper attention heads non-speech hallucination
3. Investigation of Whisper ASR hallucinations induced by non-speech audio "Bag of Hallucinations"
4. SHALLOW benchmark hallucination speech recognition 2025
5. Careless Whisper speech-to-text hallucination harms FAccT 2024
6. Lookback Lens detecting contextual hallucinations attention maps EMNLP 2024
7. Whisper cross-attention word-level confidence estimation hallucination
8. "From Text Metrics to Model Internals" Whisper hallucination detection
9. hallucination detection speech recognition sampling consistency semantic entropy perturbation 2025
10. Frieske Shi hallucinations neural automatic speech recognition
11. ASR hallucination dataset word-level labels annotated hallucinated segments release
12. Whisper hallucination condition_on_previous_text prompt repetition loop detection decoder
13. speech LLM hallucination detection audio attention ratio lookback audio tokens 2026
14. Whisper alignment heads cross-attention dynamic time warping word timestamps confidence
15. uncertainty estimation ASR hallucination token entropy baseline Whisper detection AUROC
16. token-level hallucination detection automatic speech recognition insertion errors Whisper 2026
17. multiple decoding hypotheses agreement Whisper hallucination detection temperature sampling self-consistency ASR
18. entropy-based word-level confidence estimation end-to-end ASR Tsallis Renyi insertion detection
19. Whisper prompt previous context induces hallucination contextual bias overrides acoustic evidence
20. "semantic entropy" OR "self-consistency" speech recognition hallucination detection speech LLM
21. new benchmark dataset speech recognition hallucination human annotated release huggingface 2026

Lead check:
- Careless Whisper: confirmed, FAccT 2024 [R14].
- Calm-Whisper: confirmed, Interspeech 2025 [R7].
- Baranski et al. Bag of Hallucinations: confirmed, ICASSP 2025 per the HALAS reference list [R2, R6].
- SHALLOW: confirmed as an arXiv 2025 benchmark. Venue UNVERIFIED [R12].
- Lookback Lens: confirmed, EMNLP 2024 [R17].
- Whisper cross-attention for timestamps and confidence: covered by [R9, R18, R19].
- New beyond the list: [R1, R2, R3, R4, R5, R8, R10, R15, R22].

## 6. References and reading depth

- **R1.** Jasinski, Baranski, Bartolewska, Witkowski, Kowalczyk. "From Text Metrics to Model Internals: A Study of Whisper ASR Hallucination Detection." arXiv 2606.23060, v1 22 Jun 2026, accepted at Interspeech 2026 (arXiv listing). https://arxiv.org/abs/2606.23060. Read in part: abstract and sections 1 to 5 as full-text passages, figures not viewed.
- **R2.** Baranski, Jasinski, Bartolewska, Witkowski, Kowalczyk. "HALAS: A Human-Annotated Dataset of Hallucinations of Modern ASR Systems." arXiv 2606.23048, v1 22 Jun 2026, Interspeech 2026, DOI 10.21437/Interspeech.2026-337 (arXiv listing). https://arxiv.org/abs/2606.23048. Read in part: abstract, sections 1 to 5 and references as passages, figures not viewed.
- **R3.** Glazer, Segal-Feldman, Segev, Shamsian, Buchnick, Hetz, Fetaya, Keshet, Navon. "Beyond Transcription: Mechanistic Interpretability in ASR." arXiv 2508.15882, 21 Aug 2025. https://arxiv.org/abs/2508.15882. Read in part: introduction, sections 4.1, 4.2, 4.5, appendix A. Venue UNVERIFIED.
- **R4.** Waldendorf, Awwad Shiekh Hasan, Tsymbalov. "Detecting Hallucinations in SpeechLLMs at Inference Time Using Attention Maps." arXiv 2604.19565, 21 Apr 2026. Findings of ACL 2026 per the ACL Anthology ID 2026.findings-acl.2147 (seen in search results, page not opened). https://arxiv.org/abs/2604.19565. Read in part: abstract, sections 1 to 7, tables 1 to 8.
- **R5.** Aparin, Popov, Sadekova, Yermekova. "Whisper Hallucination Detection and Mitigation via Hidden Representation Steering and Sparse AutoEncoders." arXiv 2606.07473, 5 Jun 2026. https://arxiv.org/abs/2606.07473. Read in part: abstract, section 5.1 text, table 5, conclusion. Figure AUC values not read.
- **R6.** Baranski, Jasinski, Bartolewska, Kacprzak, Witkowski, Kowalczyk. "Investigation of Whisper ASR Hallucinations Induced by Non-Speech Audio." arXiv 2501.11378, 20 Jan 2025. ICASSP 2025 per the R2 reference list. https://arxiv.org/abs/2501.11378. Read in part: abstract, sections III to VI, tables III to VII.
- **R7.** Wang, Alhmoud, Alsahly, Alqurishi, Ravanelli. "Calm-Whisper: Reduce Whisper Hallucination On Non-Speech By Calming Crazy Heads Down." arXiv 2505.12969, 19 May 2025. Interspeech 2025 (ISCA archive entry wang25b_interspeech seen in search, and the R2 reference list). https://arxiv.org/abs/2505.12969. Read in part: abstract, sections 1 to 5.
- **R8.** Balaji Shankar, Wang, Wang, Shi, Zhang, Alwan. "AURA: Uncertainty-Routed Activation Editing for Acoustic Grounding in Speech Foundation Models." arXiv 2609.23979, 21 Sep 2026. https://arxiv.org/abs/2609.23979. Read in part: abstract, sections I, II-C, IV-C to V. Venue UNVERIFIED.
- **R9.** Lee, Lee, Woo, Yan, Banerjee, Kim. "NPUsper: Eliminating Redundant Computation for Real-Time Whisper on Mobile NPUs." arXiv 2607.01108, 1 Jul 2026. https://arxiv.org/abs/2607.01108. Read in part: sections 4.1 to 4.3, appendix A. Venue UNVERIFIED.
- **R10.** Ahn, Chae, Park, Shim. "Whisper-CD: Accurate Long-Form Speech Recognition using Multi-Negative Contrastive Decoding." arXiv 2603.06193 v2, 22 Jun 2026. https://arxiv.org/abs/2603.06193. Read in part: abstract, sections 1, 2.3, 3.1 to 3.3, 4.2 to 4.4.
- **R11.** Atwany, Waheed, Singh, Choudhury, Raj. "Lost in Transcription, Found in Distribution Shift: Demystifying Hallucination in Speech Foundation Models." Findings of ACL 2025, pages 23181 to 23203 (per the R4 reference list). arXiv 2502.12414. https://arxiv.org/abs/2502.12414. Read in part: introduction, sections 3.2 to 3.4, 4.1, 5.1 agreement table. The "20 models" figure comes from a search summary and is UNVERIFIED.
- **R12.** Koudounas, La Quatra, Giollo, Siniscalchi, Baralis. "Hallucination Benchmark for Speech Foundation Models" (SHALLOW). arXiv 2510.16567, 18 Oct 2025. https://arxiv.org/abs/2510.16567. Read in part: abstract, table 2, appendices A, B.3 to B.5, D, E, limitations and reproducibility statements.
- **R13.** Frieske, Shi. "Hallucinations in Neural Automatic Speech Recognition: Identifying Errors and Hallucinatory Models." arXiv 2401.01572, 3 Jan 2024. https://arxiv.org/abs/2401.01572. Read in part: abstract only.
- **R14.** Koenecke, Choi, Mei, Schellmann, Sloane. "Careless Whisper: Speech-to-Text Hallucination Harms." FAccT 2024, pages 1672 to 1681 (per the R7 reference list). arXiv 2402.08021. https://arxiv.org/abs/2402.08021. Read in part: abstract (v2) only. The repeated-runs detail comes from a search summary and is UNVERIFIED.
- **R15.** Aggarwal, Nair, Verma, Jogi. "Adopting Whisper for Confidence Estimation." arXiv 2502.13446, 19 Feb 2025. https://arxiv.org/abs/2502.13446. Read in part: abstract, sections I, II, IV, V tables I to III. Venue UNVERIFIED.
- **R16.** Laptev, Ginsburg. "Fast Entropy-Based Methods of Word-Level Confidence Estimation for End-To-End Automatic Speech Recognition." arXiv 2212.08703. https://arxiv.org/abs/2212.08703. Read in part: abstract only. Venue and the NeMo code location are UNVERIFIED.
- **R17.** Chuang, Qiu, Hsieh, Krishna, Kim, Glass. "Lookback Lens: Detecting and Mitigating Contextual Hallucinations in Large Language Models Using Only Attention Maps." EMNLP 2024 (ACL Anthology 2024.emnlp-main.84). arXiv 2407.07071. https://aclanthology.org/2024.emnlp-main.84. Read in part: sections 2 and 3.3, appendices D.2 and D.3.
- **R18.** Yeh, Meng, Tang. "Whisper Has an Internal Word Aligner." arXiv 2509.09987, 12 Sep 2025. https://arxiv.org/abs/2509.09987. Read in part: abstract only.
- **R19.** Wagner, Thallinger, Zusag. "CrisperWhisper: Accurate Timestamps on Verbatim Speech Transcriptions." arXiv 2408.16589. Interspeech 2024 per the R2 reference list. https://arxiv.org/abs/2408.16589. Read in part: abstract only.
- **R20.** Gong, Khurana, Karlinsky, Glass. "Whisper-AT: Noise-Robust Automatic Speech Recognizers are Also Strong General Audio Event Taggers." arXiv 2307.03183. https://arxiv.org/abs/2307.03183. Read in part: abstract only. Venue UNVERIFIED.
- **R21.** Yang, Huang, Lee. "Do Prompts Really Prompt? Exploring the Prompt Understanding Capability of Whisper." arXiv 2406.05806. https://arxiv.org/abs/2406.05806. Read in part: abstract only.
- **R22.** Abbasihafshejani, Jadliwala. "Reducing Hallucinated Transcripts in Whisper via Hallucination Space Projection." arXiv 2609.04561, 3 Sep 2026. https://arxiv.org/abs/2609.04561. Read in part: abstract only.
- **R23.** Yan, Guo, Chao, Chen. "Probing and Mitigating Hallucinations in Speech-augmented Language Models for Automatic Speech Recognition via Small Language Models." arXiv 2610.25351, 18 Oct 2026. https://arxiv.org/abs/2610.25351. Read in part: abstract only.
- **R24.** OpenAI Whisper reference implementation, transcribe.py (main branch, fetched 2026-12-27). https://github.com/openai/whisper/blob/main/whisper/transcribe.py. Read in part: transcribe() defaults, decode_with_fallback, prompt reset logic. The Hugging Face transformers implementation may differ and was not checked.
- **R25.** HALAS repository README. https://github.com/DSP-AGH/HALAS (raw README fetched 2026-12-27). Read in full as summarised by the fetch tool.
- **R26.** Hugging Face API record for the HALAS dataset (gated false, private false, licence "unknown", last modified 2026-11-12). https://huggingface.co/api/datasets/MatBar99/HALAS. Read in full (API record).
- **R27.** GitHub API record for the Bag of Hallucinations repository (MIT licence, created 2025-01-17). https://api.github.com/repos/DSP-AGH/ICASSP2025_Whisper_Hallucination. Read in full (API record).
- **R28.** GitHub API record for the AURA repository (licence null). https://api.github.com/repos/balaji1312/aura. Read in full (API record).
- **R29.** GitHub API record for the NPUsper repository (licence null). https://api.github.com/repos/npusper/NPUsper. Read in full (API record).
- **R30.** GitHub API record for the Lookback Lens repository (licence null). https://api.github.com/repos/voidism/Lookback-Lens. Read in full (API record).
- **R31.** Hugging Face API record for distil-whisper/earnings22 (gated false, no licence tag). https://huggingface.co/api/datasets/distil-whisper/earnings22. Read in full (API record).
- **R32.** Zhao, Chen, Lu, Zhang, Yue, Wei. "HalluAudio: A Comprehensive Benchmark for Hallucination Detection in Large Audio-Language Models." arXiv 2604.19300. https://arxiv.org/abs/2604.19300. Read in part: abstract only.

Caveats:
- Numbers quoted from full-text passages were read through an indexing service, not from the typeset PDF. Table values could carry conversion errors. Check them against the PDF before publishing.
- Licence "null" on GitHub means no licence file was detected. It does not mean the code is free to reuse.
- Items marked UNVERIFIED were not confirmed at a primary source.
