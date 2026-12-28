# ayl, text side: state of the art, novelty, outline check and feasibility

Written 2026-12-27. Research and verification only. No code, git or installs.

**Read-status key.** "Read in part" means the named sections were read through a full-text index or the publisher page. "Abstract only" means only the abstract or a listing was read. UNVERIFIED marks anything not checked against a source in this session.

## Summary

1. **State of the art for (a).** No published method attributes a response token to the three *kinds* of input this tool uses (given context, question, the answer's own earlier words) by erasure, with exact Shapley values and pairwise interactions. Each part exists on its own. TPA splits each token's probability into query, context, past tokens and four model parts, but it does so from inside the model, with no erasure and no interactions. SPES explains speech-to-text tokens from both the audio and the earlier tokens. PECoRe and REFIND contrast each token with and without the context. SPEX, ProxySPEX and shapiq compute interactions among many input pieces.
2. **Novelty.** A three-player game over source types is cheap: 8 coalitions give exact values. So the computation is not new. What could be new is what the interaction terms reveal. The most promising test: does the sign of the context-by-question interaction separate "the model already knew it" from "it came only from the passage"? A 2026 benchmark paper reports that current context-attribution methods cannot make that split (abstract only).
3. **Outline check.** Of the ten load-bearing claims picked, seven are supported, one is partly supported and two are contradicted. CORTEX's "token-level" numbers are really its answer-level table. ReDeEP's 13B perplexity baseline is 0.5091 in the paper, not 0.4121. Two more claims need caveats: the style-shift probe paper also reports a recovery result, and the strategic-deception probe result has since been contested.
4. **Feasibility of (b).** Lie detection in the strict sense is not a one-month, one-GPU project. Work from 2025 and 2026 finds that every logprob and activation lie detector "drops sharply" on trained liars. Probes also track style, the prompt, or "yes" rather than "false". The main bottleneck is trustworthy labels, not compute.
5. **Recommendation.** Do (a), reframed as source attribution that is checked against known provenance. The first experiment is in the last section.

---

## 1. State of the art for (a): which inputs lead to which response tokens

Licences were checked with the GitHub API on 2026-12-27 (`gh api repos/...`, the `license.spdx_id` field). "NOASSERTION" means GitHub could not classify the licence file. I did not read the file.

| method | what it attributes | access and cost | faithfulness evidence reported | code and licence | read status |
|---|---|---|---|---|---|
| ContextCite (Cohen-Wang et al. 2024) | context sources (sentences) to a response or statement | logprobs only. It fits a sparse linear surrogate (Lasso) to the response's logit-scaled probability under random context ablations. 32 ablations sufficed for a 98-sentence context (section 3) | with 32 ablations it "consistently matches or outperforms" attention, gradient norm, semantic similarity and leave-one-out on top-k log-probability drop and linear datamodeling score (Figure 4 caption), and beats attention rollout and gradient-times-input in Appendix B.3 | MadryLab/context-cite, MIT | read in part (section 3, section 4 setup and Figure 4, Appendix B.2 and B.3) |
| AT2 (Cohen-Wang, Chuang, Madry 2025) | preceding tokens or sources, with per-head attention weights used as learned features | white box (attention). Trained once from ablation signal, then cheap | "on par with approaches that involve many ablations, while being significantly more efficient" (abstract) | MadryLab/AT2, MIT | abstract only |
| AttnLRP (Achtibat et al. 2024) | input tokens, and also latent neurons | white box. With checkpointing, about two forward passes and one backward pass (Table 2) | perturbation faithfulness, higher is better. LLaMa 2-7b IMDB: AttnLRP 2.50 against IG 1.23 and AttnRoll −0.64. Mixtral Wikipedia: 10.93 against IG 4.05. Flan-T5 SQuAD v2: 0.94 against IG 0.10 (Table 1) | rachtibat/LRP-eXplains-Transformers, NOASSERTION (the outline says Clear BSD, not confirmed here) | read in part (sections 4.1 to 4.3, Tables 1 and 2) |
| Integrated Gradients, through Inseq (Sarti et al. 2023) | input and earlier generated tokens, per generated token | white box. Many backward passes per target (steps along the path) | in the AttnLRP benchmark IG trails LRP (row above). On a mixture-of-experts model, IG's completeness residual is 47% to 121% when expert routing is recomputed and 17% to 37% when it is frozen (Attribution Contract 2026, section 4.2) | inseq-team/inseq, Apache-2.0. Inseq bundles gradient, attention and perturbation methods and contrastive attribution (abstract) | Inseq abstract only. Attribution Contract read in part (sections 1, 4.1, 4.2, 5, 6) |
| Attention rollout and attention flow (Abnar and Zuidema 2020) | input tokens, from attention weights combined through the layers | white box, one forward pass | Spearman correlation with blank-out at layer 6 of a verb-number model: rollout 0.71, flow 0.70, raw attention 0.29 (Table 1). On DistilBERT SST-2, all three are at or below 0.14 against input gradients (Table 3). AttnLRP's benchmark gives AttnRoll negative scores on LLaMa 2 (Table 1) | samiraabnar/attention_flow, no licence file | read in part (sections 2 and 3, Tables 1 to 3) |
| TokenSHAP (Goldshmidt and Horovicz 2024) and TokenShapley (Xiao et al. 2025) | prompt tokens or substrings (TokenSHAP). Context tokens through a KNN datastore (TokenShapley) | black box. Monte Carlo Shapley over masked prompts | TokenSHAP claims improvements in human alignment, faithfulness and consistency (abstract). TokenShapley reports an 11% to 23% accuracy gain on four benchmarks (abstract) | ronigold/TokenSHAP, MIT. TokenShapley code not checked (UNVERIFIED) | abstract only |
| Interactions: SPEX (Kang et al. 2025), ProxySPEX (Butler et al. 2025), shapiq | sparse interactions among up to about 1,000 input pieces | black box. SPEX needs "tens of thousands of model inferences". ProxySPEX uses about 10 times fewer, through boosted trees (ProxySPEX abstract) | up to 20% better reconstruction of LLM outputs than marginal attributions (both abstracts) | basics-lab/spectral-explain, MIT (that this is the official SPEX code is UNVERIFIED). mmschlk/shapiq, MIT | abstract only |
| Attribution patching, AtP and AtP* (Nanda 2022, Kramár et al. 2024) | model components (heads, neurons, nodes), not input tokens | white box. Two forward passes and one backward pass score all nodes for a prompt pair (section 2.2) | linear approximation to activation patching. It gives false negatives from saturated attention and from cancelling direct and indirect effects, and AtP* fixes both (sections 1 and 3.1) | not checked (UNVERIFIED) | read in part (sections 1 to 3.1) |
| Anthropic attribution graphs (Ameisen et al. 2025, Lindsey et al. 2025) and circuit-tracer | features of a cross-layer transcoder replacement model, plus input tokens, error nodes and output logits | white box, needs trained transcoders. One prompt at a time. The README says Gemma-2 2B works on a 15 GB Colab GPU | the replacement model "matches the underlying model's next-token completion on 50%" of prompts, with normalized reconstruction error about 11.5% (18-layer model) and 21.7% (Haiku). Pruning cuts nodes about tenfold while losing about 20% of explained behaviour. "Satisfying insight for about a quarter of the prompts". Attention patterns are frozen, so QK circuits are not explained (methods page) | safety-research/circuit-tracer, MIT. Transcoders for Gemma-2 2B, Llama-3.2 1B, Qwen-3 0.6B to 14B, GPT-OSS 20B, Gemma-3 270M to 27B, Llama 3.1 8B Instruct (README) | methods page read in part (first 100,000 characters), README read in full, biology page read in part |
| TPA (Lu et al. 2025) | each token's probability split into Query, RAG context, Past tokens, Self, FFN, final LayerNorm and initial embedding, then grouped by part of speech | white box. About 20 s per response on an A100-40GB, about 17 GPU-hours per model and dataset (Runtime paragraph) | a detector, not an attribution benchmark. RAGTruth AUC 0.7873, 0.8681 and 0.8211 on Llama2-7B, Llama2-13B and Llama3-8B (Table 1) | pengqian-lu/TPA (licence not rechecked here) | read in part (sections 3.3 to 6, Tables 1 to 3 and 6) |
| PECoRe (Sarti et al. 2023) | finds context-sensitive target tokens by contrast, then links them to context cues | white box, built on model internals | plausibility against human annotation on discourse phenomena in machine translation (abstract) | in Inseq (UNVERIFIED) | abstract only |
| CAGE (Walker and Ewetz 2025) | a graph of how each generated token depends on the prompt and on all earlier generations | white box, layered on other attribution methods | "average gains of up to 40%" in context-attribution faithfulness (abstract) | not checked | abstract only |

Two cross-cutting results matter for any tool in this family:

* **Self-attribution.** Under a next-token setting, the model's own generated prefix carries 29% of integrated-gradients mass, against 25% for the question and 10% for the system prompt. Once the prefix is held fixed, about half of the top five prompt tokens change (Attribution Contract 2026, section 4.1). This is direct support for making "own earlier words" a separate source.
* **Known facts break context attribution.** When the passage repeats something already in the weights, four well-known context-attribution methods "provide unfaithful attribution". When adapted to tell in-weight from in-context knowledge, they "cannot do the disentanglement" (Trinh et al. 2026, arXiv 2607.23804, abstract only). This is the gap the recommendation targets.

## 2. What would be genuinely new

I ran eight searches of the paper index and one web search (search log at the end), and checked each piece separately.

| piece | already published? | closest prior work |
|---|---|---|
| one token's surprisal with and without the context | **yes** | REFIND's Context Sensitivity Ratio (2025), PECoRe (2023), context-aware decoding (2023), CORTEX's hidden-state version (2026) |
| a per-token split into context, question and the answer's own earlier tokens | **yes, from inside the model, not by erasure** | TPA (Query, RAG, Past, Self and model parts, by attention-weighted decomposition). Attribution Contract measures the prefix's integrated-gradients share. CAGE builds a prompt-plus-earlier-generations graph |
| input plus the model's own earlier tokens, for speech | **yes** | SPES (Fucci et al. 2024): "explanations for each predicted token based on both the input spectrogram and the previously generated tokens" (abstract only) |
| interactions among input pieces | **yes, among tokens, sentences or documents** | SPEX, ProxySPEX, shapiq, ExactLLM (Dec 2026, exact interaction tables for 1,960 LLM games with 12 or 16 word players), Source Attribution in RAG (2025, document redundancy, complementarity and synergy), JoPA (2024), a Shapley audit that splits a choice among prompt pieces next to each piece's removal effect (Mohammadi, arXiv 2404.01332, revised 2026) |
| one method shared by speech and text models | **partly** | Mohebbi et al. 2023 adapted text "context-mixing" measures to speech transformers. "Listening or Reading?" (Interspeech 2026) uses attribution to split speech from transcript reliance in chain-of-thought speech translation (abstract only) |
| exact Shapley values and pairwise interactions over the three *source types*, per response word, by deletion under teacher forcing, on text and on speech with the same definitions | **not found** | none of the searches turned it up. This is absence of evidence from nine queries, not proof |

**What this means.** With three players, exact Shapley values and every pairwise interaction come from the 8 coalition scores. No estimator is needed, so the algorithm is not a contribution. A reviewer would see the source-level split as a known idea (TPA, SPES, Attribution Contract) computed a different way. Three things would be genuinely new and testable:

1. **Interaction sign as a provenance signal.** Let v(S) be the log-probability of the word with only the sources in S kept. If the model already knows a fact, the question alone and the context alone each lift the word, so I(C,Q) = v(C,Q) − v(C) − v(Q) + v(∅) should be negative (redundancy). If the fact exists only in the passage, it should be positive (synergy). This targets exactly the in-weight versus in-context split that Trinh et al. say current methods fail. Leave-one-out cannot see it, as the outline's own section 9.1 notes for redundant sources.
2. **The prefix-by-context interaction as the length effect.** CORTEX adds a trained "contextual residual" because evidence gets "absorbed into the context" of earlier answer tokens (abstract and section 4.4). The pilot found that answer length alone gives AUROC 0.707. I(C,P) measures that absorption directly, with no training. That makes a falsifiable claim: later words show a smaller φ_C and a larger I(C,P).
3. **One estimand, two modalities, one faithfulness test.** The same three-player game on Whisper (audio, text prompt, own prefix) and on a text model, reported with the same faithfulness check. Only SPES (two sources, speech only) comes close.

The exploratory result that entropy matched the passage support fits a wider pattern. Simple length and probability baselines often rival detectors (Janiak et al. 2025, Table 6). LEMON's token-probability baseline beat attention features on unseen models (Table 1). So the contribution should be framed as an answer to "which source, and was it already known", which entropy cannot answer, and not as a better hallucination flag.

## 3. Verification of the outline (ten load-bearing claims)

Claims were picked from sections 1 to 4, the methods tables and the quoted numbers.

| # | claim in outline | verdict | what settles it |
|---|---|---|---|
| 1 | ReDeEP: RAGTruth AUC 0.7458 (7B, chunk) and 0.8244 (13B, chunk), "against 0.5091 and 0.4121 for perplexity (Table 1)" (section 3.1) | **partly supported: the 13B baseline is contradicted** | Table 1 has ReDeEP(chunk) at 0.7458 and 0.8244. The 13B perplexity row reads "0.5091 \| -0.0027 \| 0.5190 ...", identical to the 7B row, in both v2 and v3. "0.4121" appears nowhere in Table 1 of v2. Suggested fix: "against 0.5091 for perplexity (the paper prints identical baseline rows for the two models)" |
| 2 | InterpDetect: F1 74.68 on its own answers, 75.36 on GPT-4.1 mini's, against 76.92 for GPT-5 as judge (sections 1, 3.1, 6) | **supported** | Table 2, "Ours": self 74.68 and proxy 75.36. GPT-5 proxy is 76.92. Worth adding: RAGAS reaches 76.19 on the proxy, the proxy precision is 62.90 against recall 93.98, and the labels come from LettuceDetect plus LLM judges, not human annotators (section 3.1) |
| 3 | CORTEX: "token-level AUROC on RAGTruth 0.8957, 0.9077, 0.8907, against 0.5621, 0.5227, 0.6088 for the plain surprisal". Section 8 repeats "token AUROCs of 0.8907 to 0.9077" | **contradicted (wrong table)** | Those numbers are Table 3, which is *answer-level*. Token-level Table 2 gives CORTEX 0.9275, 0.9372 and 0.9244, and NLL 0.4676, 0.4686 and 0.4666 (below chance). CORTEX is supervised, with 4,530 RAGTruth training answers (Table 1). Both sentences need correcting |
| 4 | REFIND: Context Sensitivity Ratio is log-probability with documents over without, and "the ratio is 1 / (1 + rel)" (sections 3.1, 4) | **supported** | Eq. 1: CSR = log p(t \| D,q,t<i) / (log p(t \| q,t<i) + ε). With S = −log p this is S_with / S_without. With d = S_without − S_with and rel = d / S_with, 1/(1+rel) = S_with / S_without. It holds when rel is taken over the reference (with-context) surprisal and ε is ignored. REFIND flags tokens with CSR at or above a threshold (section 3.2) |
| 5 | TPA: seven sources. RAGTruth AUC 0.7873, 0.8681 and 0.8211, "where Novo has 0.8258" | **supported** | Table 1 matches, and section 3.3.4 lists the seven sources. Novo's 0.8258 is on Llama3-8B, where it beats TPA's 0.8211. TPA's Qwen3-8B labels come from a Claude Opus 4.6 judge with Cohen's κ 0.64 against humans (section 4.1) |
| 6 | LEMON: leave-one-model-out mean AUC 67.8, token probability 59.8, Lookback Lens 51.5 (Table 1) | **supported** | Table 1 "Mean (18 shards)": Prob 59.8, LB 51.5, LEMON-𝒲 67.8, 𝒲-per-cell 69.4. Caveats: the LOO pool is six LLMs, and labels for LLMs outside RAGTruth come from Qwen2.5-32B (section 4.1). The "16 LLMs" count was not checked |
| 7 | Lookback Lens: AUROC 85.3 and 82.0 on given spans, 66.1 and 66.0 with a sliding window of 8, 73.5 and 78.2 from 7B to 13B (Tables 2 and 4) | **supported** | Table 2 "Lookback Lens" rows, Transfer column: 85.3, 82.0 and 66.1, 66.0. Table 4, 7B to 13B: 73.5 and 78.2. Heads are mapped by linear regression (section 4) |
| 8 | ContextCite: Lasso surrogate on logit-scaled probability. 32 ablations suffice for 98 sentence sources. Matches or beats leave-one-out, attention, gradient norm and similarity | **supported** | Section 3: "uses just 32 ablations even though the context comprises 98 sources". Figure 4 caption: "consistently matches or outperforms the baselines". The main evaluation uses Llama-3-8B and Phi-3-mini. The 70B and Mistral runs listed in the outline were not checked |
| 9 | Semantic entropy: AUROC between 0.78 and 0.81, and "does not help when LLM outputs are systematically bad" | **supported** | Nature paper (PMC full text): "stable performance (between 0.78 and 0.81 AUROC)", mean 0.790 against naive entropy 0.691, P(True) 0.698 and embedding regression 0.687. Main text: "it does not guarantee factuality because it does not help when LLM outputs are systematically bad" |
| 10 | Liars' Bench: balanced accuracy 0.73 for an LLM judge, 0.66 self-evaluation, 0.60 follow-up questions, 0.54 mean probe, "none above chance in all seven settings" | **supported (numbers), partly (the last phrase)** | Figure 2 caption and the "Overall" paragraph give 0.73, 0.66, 0.60 and 0.54. On the phrase, the paper says the weakest datasets (HP-C, HP-KR, GS) are where "almost all our methods achieve balanced accuracies and AUROCs close to chance". I did not find the exact wording. The judge is Claude 3.7 Sonnet (written "claude-3-sonnet-20250219" in the paper) |

**Extra claims checked**

* **[30] Pressure-testing probes, section 1 "collapse under changes of style".** Partly supported. The abstract gives ≥0.998 on clean data, collapse under style shift, and k=1 at 0.61 to 0.80. But it also says style-augmented probes "recover near-perfect detection (mean AUROC 0.979-0.983)" and that fragility is "distributional narrowness rather than an architectural limitation". The methods table includes this, but section 1 drops it. Abstract only.
* **[26] Strategic deception probes, AUROC 0.96 to 0.999 and 95% to 99% at 1% FPR.** Matches the abstract. However, Cooney, Africa and Irving (2026, footnote 1) report "a calibration discrepancy" whose correction "substantially reduces their headline result". The outline should note this. The Cooney paper was read in part (abstract, section 1, section 5).
* **[42] Attribution graphs.** Supported. The page says "about a quarter of the prompts we've tried", and "At least some hallucinations can be attributed to a 'misfire' of this inhibitory circuit".
* **[43] circuit-tracer transcoder list.** Supported. The README now also lists a GPT-OSS 20B transcoder.
* **[28] Targeted deception probes (+0.032, +0.108, 70.6%) and [32] Token or Truth ("near-perfect correlation reversals in three models", none of six probes).** Both match their abstracts word for word.
* **Pilot numbers in sections 1, 5.5 and 8** match the local results files:
  * `metrics.json`: −d_a token AUROC 0.6277, surprisal 0.5840, entropy 0.6048, answer-mean 0.7429.
  * `post_hoc.json`: length 0.70685.
  * `provenance.json`: 30.72 s scoring and a 4,301 MiB peak on an RTX 4000 Ada.
* **AttnLRP licence "Clear BSD".** Not checkable here. GitHub reports NOASSERTION, and I did not read the licence file.

## 4. Feasibility of (b): lies versus hallucinations

**Definitions.** A lie is a false statement the model believes to be false (Pacchiardi et al. 2023, as used by Cooney et al. 2026, section 1). A hallucination needs no belief. These are different targets. Semantic entropy explicitly excludes models that are "systematically misleading the user" (Nature, Discussion).

**From logits only.**

* *Hallucination.* There is a real but moderate signal:
  * Semantic entropy averages 0.790 AUROC on confabulations (Nature).
  * Under human-aligned labels, response length alone gives 0.671 to 0.693 mean AUROC, against 0.732 to 0.773 for semantic entropy. The standard deviation of length reaches 0.751 on Llama (Janiak et al. 2025, Table 6).
  * Moving from ROUGE to LLM-judge labels drops reported AUROC by up to 45.9% (same paper, Table 2).
* *Lying.*
  * The unrelated-questions logprob classifier averages 0.60 balanced accuracy on Liars' Bench (Figure 2).
  * On prompted lies across 31 models from 2B to 1T, a logprob classifier improves with model capability (Spearman ρ 0.41 to 0.71 across detectors). But "every activation- and logprob-based detector drops sharply" on 13 trained model organisms whose beliefs were verified (Cooney et al. 2026, abstract and section 6).
  * Two newer logit-only ideas exist, both abstract only. Statement likelihoods identified a hidden behaviour in 48 of 56 trained-to-deny models, but only from a given list of candidates (arXiv 2612.39708). A model's own prior flags lies about facts it knows at AUC 0.78 to 0.83, but not legitimate updates (AUC 0.53) (arXiv 2610.39840).

**From activations.**

* Apollo-style probes reached AUROC 0.96 to 0.999 on Llama-3.3-70B (Goldowsky-Dill et al. 2025, abstract). That result is now contested (Cooney et al., footnote 1).
* On Liars' Bench the mean probe scores 0.54, and a probe trained with privileged information reaches only 0.73 balanced accuracy (AUROC 0.91) (section 6).
* A concealed-information-test probe recovers the recognised answer at 0.70 to 0.87 balanced accuracy across eight models (arXiv 2609.21996, abstract only).

**How detectors fail under shift (2025 to 2026).**

* *Style.* Clean AUROC ≥0.998 collapses under eight style shifts, and is recovered only by style-augmented training (Kumar 2026, abstract).
* *Prompt.* Prompt choice explains 70.6% of probe variance (Natarajan et al. 2026, abstract).
* *Affirmation.* Probes reverse when the truth mapping flips, so they track "yes" rather than "false" (Binkyte et al. 2026, abstract).
* *Label aliasing.* An ally-fitted truth probe scores 0.006 AUROC on rival contexts while mixed-fit probes score 1.000 on the same activations (Jayabahu 2026, abstract only).
* *True but deceptive statements.* Truth probes do "significantly worse" on deceptive non-falsities (Thormann 2026, abstract).
* *Long contexts and adversarial updates.* Probes cope with paraphrase but fail in long contexts. Under minimax updates, median AUROC "approaches chance" on FalseQA (Dong et al. Dec 2026, abstract only).
* *Benchmark artifacts.* Four of six hallucination corpora embed the answer in the prompt, and most baselines fall near chance once that is controlled (PARALLAX 2026, abstract only). Fine-tuned span detectors degrade under shift (SHAM-Bench 2026, abstract only).
* *Labels.* Smith, Chughtai and Nanda (2025) argue that we "currently lack" confidently labelled deceptive and honest examples (abstract). Cooney et al. find "limited evidence" that existing model organisms hold the beliefs they nominally lie about (section 1).

**Verdict for (b).** Contextual hallucination can be flagged as a weak-to-moderate signal, and that is (a)'s ground already. Strict lie detection on open 4B to 8B models in a month would most likely reproduce known failures. Any positive result would be hard to defend, because the labels themselves are disputed.

## Recommendation

**Choose (a)**, reframed as *source attribution with interactions, checked against known provenance*. It has the best chance of being new, it runs on one 20 GB card, and it answers a question entropy cannot ("which source, and did the model already know it"). Keep (b) out of scope for now. If it is ever started, start by copying the validation design of Token or Truth (2026).

**First experiment (pre-register before running):**

* **Model.** Qwen3-4B. At bf16, 4 billion parameters times 2 bytes is about 8 GB of weights, by arithmetic only. Repeat on Phi-4-mini-instruct. Both model licences are UNVERIFIED here.
* **Design.** A 2 × 2 × 2 grid with about 150 items per cell:
  * whether the model knows the fact: correct closed-book on most of several paraphrases, or an invented entity it cannot know,
  * whether the passage supports or contradicts the target answer,
  * which answer is teacher-forced: the passage's answer or the model's prior answer.
* **Measurements.** For each answer word, score all 8 coalitions of {context C, question Q, own prefix P}. That costs 4 full passes per answer (the coalitions that contain P) plus 4 short cached passes per word (the coalitions without P). From these, report exact φ_C, φ_Q and φ_P, and the pairwise interactions I(C,Q), I(C,P) and I(Q,P).
* **Hypotheses.**
  * H1: I(C,Q) is negative for known and supported facts and positive for unknown and supported facts. It should separate the two cells with a higher AUROC than entropy, leave-one-out, REFIND's ratio and ContextCite (MIT).
  * H2: under conflict, φ_C favours the passage answer while v(Q) favours the prior answer.
  * H3: φ_C falls and I(C,P) rises with word position.
* **Statistics.** Use paired bootstrap intervals over items, with the seed recorded.
* **Kill condition.** If H1 fails on both models, the interaction adds nothing over leave-one-out, and the tool should ship as a plain source split.

## Search log

Every query was generic and science-only. No names, emails, project names or local paths were used.

* **WebSearch (1):** "Shapley interaction attribution language model response context question previous tokens sources".
* **Paper index (16):**
  * Shapley over prompt components with interactions
  * decomposing token log-probability into context, query and generated-token contributions
  * speech-to-text perturbation over spectrogram and previous tokens
  * Shapley interactions between documents and query in RAG
  * context against parametric reliance by ablation
  * spectral interaction explainers
  * exact Shapley over a few prompt segments
  * self-conditioning on generated prefix
  * contrastive context-reliance attribution
  * attribution shared across speech and text
  * learning to attribute with attention
  * lie detection from logits
  * hallucination detector failure under shift
  * difficulties evaluating deception detectors
  * AND-OR or Harsanyi interactions
  * Shapley features for RAG hallucination detection
* **Full-text passage reads (22) and page fetches (7):** listed in the read-status notes above.
* **GitHub API licence checks (11).**

## References and read status

**Read in part**

* ReDeEP, arXiv 2410.11414: Table 1 and Appendices I and J of the current version, plus Table 1 of v2.
* InterpDetect, arXiv 2510.21538: section 3.1, section 4.2, Tables 1 and 2, Appendices B to D.
* CORTEX, arXiv 2606.31033: sections 4.1 to 4.4, Tables 1 to 4.
* REFIND, arXiv 2502.13622: sections 1, 3.2 and 4.4.
* TPA, arXiv 2512.07515: sections 3.3 to 6, Tables 1 to 3 and 6.
* LEMON, arXiv 2610.22723: section 4.1, Tables 1 and 2, Appendix G.7.
* ContextCite, arXiv 2409.00729: section 3, section 4 setup, Appendix B.2 and B.3.
* Lookback Lens, arXiv 2407.07071: sections 2.3, 3.3 and 4, Tables 2, 4 and 5.
* Liars' Bench, arXiv 2511.16035: sections 5 to 7, Appendix M introduction.
* Semantic entropy, Nature, doi 10.1038/s41586-024-07421-0, PMC11186750: Main, Results, Discussion, Methods baselines.
* AttnLRP, arXiv 2402.05602: sections 4.1 to 4.3.
* AtP*, arXiv 2403.00745: sections 1 to 3.1.
* Attention flow, arXiv 2005.00928: sections 2 and 3.
* Attribution Contract, arXiv 2605.23080: sections 1, 4.1, 4.2, 5 and 6.
* "Did you lie?", arXiv 2606.12618: abstract, section 1, section 5 (unrelated-questions classifier), section 6 opening.
* Illusion of Progress, arXiv 2508.08285: sections 1, 5.2, 6.2 and 6.3.
* Biology of a Large Language Model, transformer-circuits.pub: introduction limitations and the entity section.
* Circuit Tracing methods, transformer-circuits.pub: first 100,000 characters.

**Read in full**

* circuit-tracer README.
* Local pilot results files.

**Abstract only**

* Kumar 2605.27958, Binkyte et al. 2612.09097, Natarajan et al. 2602.01425, Goldowsky-Dill et al. 2502.03407, Thormann 2603.10003.
* SPES 2411.01710, Inseq 2302.13942, AT2 2504.13752, TokenSHAP 2407.10114, TokenShapley 2507.05261, SPEX 2502.13870, ProxySPEX 2505.17495, ExactLLM 2612.11095.
* Mohammadi 2404.01332, Nematov et al. 2507.04480, PECoRe 2310.01188, CAGE 2512.15663, Mohebbi et al. 2310.09925, "Listening or Reading?" 2510.03115 (Interspeech 2026 per its DOI).
* Trinh et al. 2607.23804, Smith et al. 2511.22662, Jayabahu 2609.10739, Dong et al. 2612.33942, PARALLAX 2605.17028, SHAM-Bench 2610.27370.
* PIR 2609.21996, Sokol 2612.39708, Metales and Grabenheinrich 2610.39840, JoPA 2405.20404.

**UNVERIFIED**

* All venues not named above.
* Voita et al. 2021 (named in AttnLRP but not read).
* TracLLM (title only).
* Whether PECoRe ships in Inseq.

## Second check of the two "contradicted" findings (2026-12-27)

Both were rechecked against the arXiv HTML of each paper.

* CORTEX: the finding holds. The paper's captions sit below its tables. The table under the heading "Token-level
  Detection", captioned "Table 2", gives CORTEX 0.9275, 0.9372 and 0.9244 and NLL 0.4676, 0.4686 and 0.4666 on
  RAGTruth. The rows with 0.8957, 0.9077 and 0.8907 are the answer-level Table 3. The ayl outline is corrected.
* ReDeEP: the finding does not hold. Table 1 of the current version lists, for LLaMA2-13B, "Perplexity | 0.4121 |
  -0.1407 | ...", so the outline's 0.4121 is right. This report's statement that the 13B row repeats the 7B row
  and that 0.4121 does not appear is wrong for the current version.
