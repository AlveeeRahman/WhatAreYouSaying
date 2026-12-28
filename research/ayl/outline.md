# `ayl` outline: which source each word of a language model's answer leans on

Research outline for the maintainer's approval. Branch `research/ayl`, written 2026-12-25. Nothing here is
built into the `ways` package. Numbers from papers carry their reference in brackets, and numbers from
this branch's own run are marked **pilot**. "Read in part" in the reference list means the parts named
there, not the whole paper.

## 1. The answer in one paragraph

`ayl` should start as the text twin of the WAYS erasure test and of the three-source mode built for
1.0.0 (fix 3 on `release/v1.0.0`): score a language model's answer under teacher forcing, take away one
source at a time (the retrieved or given context, the user's prompt, and the answer's own earlier
words), and report for every token and every claim the change in surprisal in nats, with a gradient map
over the context as a second, weaker reading in the manner of `cross-check`. Three things support this
order. First, several of the strongest published detectors of ungrounded output rest on this split
between what the context supplies and what the model supplies by itself [1] [2] [3] [4] [5] [6], and the
same idea has been applied to machine translation [9] and proposed for Whisper [11], so it is the
best-supported family that WAYS's machinery fits without new theory. Second, it needs only the
probability of a given text, so it runs on any local open model, on a server that scores given text,
and, through a small local proxy model, on the text of an API model, where one paper reports an F1 of
75.36 on GPT-4.1 mini's answers [2]. Third, it says what it measures: which source a word depends on, not whether
the model meant to mislead. The pilot on this branch shows that the signal exists but is weak on its
own, a token-level AUROC of 0.628 against 0.584 for the plain surprisal and 0.605 for the entropy
(**pilot**, section 8), so `ayl` must always report its scores next to those baselines and must not call
a single score a detector. Lying in the strict sense, an output that contradicts what the model
represents as true, cannot be read from probabilities alone. It needs probes on the activations, whose
published results collapse under changes of style [30], depend on the prompt that trained them [28] and
can track an affirmative answer instead of a false one [32], so it belongs in a later, clearly
experimental mode and never in the first release.

## 2. Definitions, and what each kind of access can catch

* **Hallucination** is output that is not supported by the input or by fact. Two kinds matter here.
  A *faithfulness* or *contextual* hallucination is not supported by the context the model was given,
  as in RAGTruth's span labels [45] and Lookback Lens's task [12]. A *factuality* hallucination is false
  about the world with no context at all, as in TruthfulQA [47] or the confabulations that semantic
  entropy targets [35].
* **Lying** is output that is false while the model "knows" the truth in a demonstrable sense, the
  definition of [39]. In activation terms, the model's internal state represents the statement as false
  and the output asserts it [20] [24]. MASK separates this honesty from accuracy by first eliciting the
  model's belief and then testing whether it contradicts that belief under pressure [41].
* **Deception without lying** is output meant to create a false belief without stating anything false,
  for example a true but misleading statement. [29] builds a dataset of such deceptive non-falsities and
  finds that truth probes which detect false outputs well do "significantly worse" on them. Strategic
  deception in [26] (concealing insider trading, sandbagging) mixes both kinds.

| kind | from the text alone (black box) | from logits of a given text | from activations and gradients (white box) |
|---|---|---|---|
| contextual hallucination | yes, by checking the claim against the context with another model (NLI, an LLM judge [2]) | yes, by taking the context away and seeing whether the word loses probability [6] (this outline and its pilot) | yes, by how the context reaches the word: copying heads and knowledge FFNs [1], attention on the context [12], relevance [17], the source's share of the evidence [9] |
| factuality hallucination | partly, by consistency across samples [35] [36] or an external source | partly, by uncertainty [35]. A model can be confidently wrong, and [35] states it "does not help when LLM outputs are systematically bad" | partly, by probes of correctness [25] [33], which [25] finds "fail to generalize across datasets" |
| lying | weakly, by follow-up questions [39] or an LLM judge, which [40] finds best on average at a balanced accuracy of 0.73 and still missing lies that cannot be determined from the transcript | not in general. A confident lie can have low surprisal, and a probability cannot tell "believes" from "knows and says otherwise" | in principle, by truth and deception probes [20] [24] [26], with the failures listed in section 9 |
| deception without lying | only with the situation in view, and no method read here measures it from the text | no | weakly. Truth probes miss it [29], and deception probes track "something close to morality" [26] |

So `ayl` as proposed here catches the first row, gives a partial reading of the second, and makes no
claim about the last two.

## 3. Methods

The table groups the methods by family. "Access" is black box (text only), logprobs (the probability
of a given text) or white box (weights). Licences are the GitHub licence of the official code, checked
through the GitHub API on 2026-12-25. "None" means the repository has no licence file, so its code may
not be copied into an MIT package and would have to be reimplemented from the paper.

### 3.1 Context against parametric knowledge

| method | signal | access | models | datasets | results | code and licence | failure modes | fit with WAYS |
|---|---|---|---|---|---|---|---|---|
| ReDeEP [1] | external context score of copying heads and parametric knowledge score of later FFNs, combined by regression | white box | LLaMA2-7B-Chat, LLaMA2-13B-Chat | RAGTruth, Dolly (AC) | RAGTruth AUC 0.7458 (7B, chunk) and 0.8244 (13B, chunk), against 0.5091 and 0.4121 for perplexity (Table 1) | Jeryi-Sun/ReDEeP-ICLR, none | needs head and layer selection per model, which [3] calls "extensive hyperparameter tuning" | the same split as fix 3's audio against earlier text, read from inside the model |
| InterpDetect [2] | ReDeEP's two scores per layer and head, fed to a classifier | white box on a proxy model | Qwen3-0.6b as scorer, answers from Qwen3-0.6b and GPT-4.1 mini | FinQA from RAGBench, 1,852 answers | answer-level F1 74.68 on its own answers and 75.36 on GPT-4.1 mini's answers, against 76.92 for GPT-5 as judge (Table 2) | pegasi-ai/InterpDetect, MIT | labels come from LettuceDetect and LLM judges, recall above precision | shows that a small open model can score a big model's text, the route `ayl` needs for APIs |
| LUMINA [3] | distance between next-token distributions with the real documents and with random ones, and the layer at which the predicted token settles | white box | Llama2-7B/13B, Llama3-8B, Mistral-7B | RAGTruth, HalluRAG | up to +13 % AUROC over prior utilisation-based methods on HalluRAG (abstract) | deeplearning-wisc/LUMINA, MIT | needs a set of random documents per item, not read further | its "replace with random documents" is the second way to take a source away (pilot: no different from removal, section 8) |
| TPA [4] | each token's probability split into seven sources: query, RAG context, past tokens, self token, FFN, final LayerNorm, initial embedding, then grouped by part of speech | white box | Llama2-7B/13B, Llama3-8B, Mistral-7B, Qwen3-8B | RAGTruth, Dolly (AC) | RAGTruth AUC 0.7873 (Llama2-7B), 0.8681 (13B), 0.8211 (Llama3-8B), where Novo has 0.8258 | pengqian-lu/TPA, MIT | white box only, needs a POS tagger, higher cost than a probe (its Limitations) | the closest prior work to a per-token source split, with "past tokens" as source (c) |
| CORTEX [5] | hidden-state changes of each answer token with and without the documents, plus a term for evidence carried by earlier answer tokens, then a classifier and smoothing | white box | Llama-3.1-8B-Instruct, Qwen3-8B, Mistral-7B-Instruct-v0.2 | RAGTruth (QA), HalluRAG | token-level AUROC on RAGTruth 0.9275, 0.9372, 0.9244, against 0.4676, 0.4686, 0.4666 for the plain negative log-likelihood (Table 2), and answer-level 0.8957, 0.9077, 0.8907 against 0.5621, 0.5227, 0.6088 (Table 3) | no link found | supervised, and its earlier-token term exists to cut false positives on "tokens whose evidence has already been absorbed into the context" (abstract) | a post-hoc reading by an open model of answers other models wrote (its appendix on representation extraction), like the API path of `ayl`, and its earlier-token term is the reason `ayl` needs source (c) |
| REFIND [6] | Context Sensitivity Ratio, the log-probability of a token with the retrieved documents divided by the one without, against a threshold | logprobs | not read | Mu-SHROOM, nine languages | best average IoU against XLM-R and FAVA (abstract and results text) | oneonlee/REFIND, none | needs a retriever and a threshold | the same two surprisals as WAYS's rel score: the ratio is 1 / (1 + rel) |
| Context-aware decoding [7] | contrast of output probabilities with and without the context | logprobs | OPT, GPT, LLaMA, FLAN-T5 | summarisation, knowledge conflicts | 14.3 % gain for LLaMA in factuality metrics (abstract) | not checked | a decoding method, not a detector | the same two passes, used to steer instead of to explain |
| Conditional PMI [8] | pointwise mutual information of source and token, used when the model is uncertain | logprobs | summarisation models | XSum | lowers the probability of hallucinated tokens at similar ROUGE (abstract) | not checked | decoding method | Δ with and without the source is a pointwise mutual information |
| Source contribution in NMT [9] | share of a translation's evidence from the source sentence (ALTI+) | white box | a WMT18 German-English Transformer | the annotated set of [10] | AUC 84.9 on all hallucinations and 98.7 on fully detached ones, against 83.0 and 93.5 for sequence log-probability, and precision at 90 % recall 67.4 against 31.0 on fully detached ones (Table 1) | not checked | sentence-level, one model | the seq2seq case WAYS already handles: "detached from the source" is the audio share |
| Residual Stream Contrast [11] | the same decoded transcript forced through Whisper with real and with null audio, and the shift of the decoder's residual trajectory | white box | Whisper, Whisper-small for the head analysis | a 325-row subset (not read further) | the best single detector on that subset at .948 AUROC (abstract) | not found | only the abstract was read | fix 3's source (a) read from the residual stream instead of the surprisal |

### 3.2 Attention

| method | signal | access | models | datasets | results | code and licence | failure modes | fit with WAYS |
|---|---|---|---|---|---|---|---|---|
| Lookback Lens [12] | per head, attention on the context divided by attention on the context and the new tokens, averaged over a span, into a linear classifier | white box (attention weights) | LLaMA-2-7B-Chat, transfer to 13B | CNN/DM (1,000), NQ (2,655), XSum, MT-bench | AUROC 85.3 (QA to summaries) and 82.0 (summaries to QA) on given spans, 66.1 and 66.0 with a sliding window of 8, 73.5 and 78.2 from 7B to 13B (Tables 2 and 4) | voidism/Lookback-Lens, none | needs about 1k to 2k labelled examples, and the 7B to 13B transfer fits a linear map between the two models' heads on training examples (section on cross-model transfer) | a cheap third reading for `cross-check`, available from the same full pass |
| LEMON [13] | an equivariant graph network over attention maps, scoring after every token | white box (attention maps) | 16 LLMs from 135M to 13B | RAGTruth, Mu-SHROOM, PsiloQA, jailbreak sets | zero-shot leave-one-model-out mean AUC 67.8, where plain token probability has 59.8 and Lookback Lens 51.5 (Table 1) | "Code will be released soon" | trained monitor, absolute AUC moderate | shows that a probability baseline beats attention features on a new model, a warning for the attention reading |

### 3.3 Gradients and attribution

| method | signal | access | models | datasets | results | code and licence | failure modes | fit with WAYS |
|---|---|---|---|---|---|---|---|---|
| Integrated Gradients [14] | path integral of gradients from a baseline input | white box | the paper's image and text models | not hallucination | an attribution method, axioms of sensitivity and implementation invariance (abstract) | not checked | baseline choice, many backward passes | the gradient half of `cross-check` |
| IG features for hallucination [15] | IG token attributions, softmax probabilities and activations into a classifier | white box | not read | open-ended QA | "up to 0.80 AUROC" (abstract) | not checked | supervised | gradient features as an input to a calibrated flag |
| AttnLRP [16] | relevance propagation with rules for softmax and bilinear attention, cost of about one backward pass | white box | LLaMa 2, Mixtral 8x7b, Flan-T5, ViT | faithfulness benchmarks | "surpasses alternative methods in terms of faithfulness" (abstract) | rachtibat/LRP-eXplains-Transformers, Clear BSD (no patent grant) | model-specific rules | the most faithful gradient-family map found, a candidate for the second reading |
| LRP4RAG [17] | context-to-answer relevance matrix from LRP into a classifier | white box | Llama-7B/13B on RAGTruth, Qwen2.5-3B on Dolly-15k | RAGTruth (989 answers), Dolly-15k (2,000) | accuracy 77.2 % with a classifier (introduction), about 60 % with a plain threshold (RQ1) | not checked | needs a classifier, the paper finds the larger model harder | the relevance twin of the ablation map |
| ContextCite [18] | linear surrogate fitted by Lasso to the response's logit-scaled probability under random context ablations | logprobs | Llama-3-8B and 70B, Mistral-7B-Instruct-v0.2, Phi-3-mini | CNN DailyMail, Hotpot QA, Natural Questions, TyDi QA, MS MARCO | matches or beats leave-one-out, attention, gradient norm and similarity (results text), and 32 ablations suffice for 98 sentence sources (Figure 2) | MadryLab/context-cite, MIT | attributes, does not flag | erasure over context sentences with a sparse fit, the cheap form of the per-claim context map |
| Grad-CAM [19] | gradient-weighted activations, pooled over positions | white box | CNNs | images | the method WAYS's `aud-cam` adapts per encoder layer | not checked | WAYS found the pooled map uninformative per token on its encoders (`token_cam` in `ways/latent.py`) | gradient times activation per layer over the context positions is the direct twin of `aud-cam --tokens` |

### 3.4 Probes for truth and deception

| method | signal | access | models | datasets | results | code and licence | failure modes | fit with WAYS |
|---|---|---|---|---|---|---|---|---|
| SAPLMA [20] | classifier on hidden activations of a statement | white box | several base LLMs | true and false statements | 71 % to 83 % accuracy depending on the model (abstract) | not checked | sentence probability depends on length and word frequency (abstract), probes generalise poorly [25] | a later, separate mode |
| CCS [21] | an unsupervised direction with consistency constraints (a statement and its negation) | white box | 6 models | 10 question-answering datasets | outperforms zero-shot accuracy by 4 % on average without labels (abstract) | not checked | yes-no questions only | none in the first release |
| Representation engineering [22] | reading vectors from contrasting prompts, used for honesty among other concepts | white box | not read | several | "simple yet effective" (abstract) | andyzoujm/representation-engineering, MIT | the basis of the instruction-pair probes below | none in the first release |
| Geometry of truth [23] | linear structure of true and false statements, difference-in-mean probes | white box | not read | curated true and false datasets | probes transfer across datasets and interventions flip truth (abstract) | saprmarks/geometry-of-truth, none | simple statements only | none in the first release |
| Truth is universal [24] | a two-dimensional subspace with a general truth direction and a polarity-sensitive one | white box | LLaMA2-13B, LLaMA3-8B, Gemma-7B, Gemma-2-27B, Mistral-7B | true and false statements, real-world lies | 94 % accuracy (abstract) | sciai-lab/Truth_is_Universal, MIT | earlier probes failed on negated statements, which this fixes | the best-supported truth probe, for a later mode |
| LLMs know more than they show [25] | probes on the exact answer tokens | white box | Mistral-7B, Llama3-8B and their instruct versions | several (not counted here) | better error detection, but detectors "fail to generalize across datasets" (abstract) | technion-cs-nlp/LLMsKnow, MIT | skill-specific, no universal truth direction | the exact-answer idea matches per-claim scoring |
| Strategic deception probes [26] | logistic probe after layer 22 of 80, trained on instruction pairs or role-play, mean over tokens | white box | Llama-3.3-70B-Instruct | role-play, insider trading, sandbagging, Alpaca control | AUROC 0.96 to 0.999, 95 % to 99 % of deceptive answers caught at 1 % false positives on control chat (abstract) | ApolloResearch/deception-detection, none | tracks morality as well as honesty, averaging over tokens misses partial deception (section 4.1) | none in the first release |
| Black-to-white boosts [27] | an LLM monitor with and without the probe scores of [26] | white box plus a judge | Llama-3.3-70B-Instruct, judged by claude-sonnet-3.5 | five deception datasets | "weak but encouraging" gains, and on Backdoors the white-box monitor is worse than the black-box one (results text) | not checked | the monitors are stronger than the model they watch (Limitations) | a method for judging whether white-box access adds anything |
| Targeted deception probes [28] | probes matched to a deception type | white box | Gemma-2-9B, Llama-3.3-70B-Instruct | several deception sets | +0.032 AUC for one universal probe, +0.108 with matched probes, prompt choice explains 70.6 % of variance (abstract) | not checked | no universal deception detector | none in the first release |
| Limits of the lie detector [29] | truth probes applied to deceptive true statements | white box | six open LLMs (Llama-3.1, Qwen2.5, Mistral) | its own deceptive non-falsities | probes do "significantly worse" on deceptive non-falsities (abstract) | not checked | the blind spot is the point | the reason `ayl` must not equate falsity with lying |
| Pressure-testing deception probes [30] | linear and multi-dimensional probes across styles | white box | Gemma 3, 1B to 27B | 8 style shifts | AUROC at least 0.998 on clean data, collapse under style shift, 0.979 to 0.983 with style-augmented training (abstract) | not checked | a single direction gives 0.61 to 0.80 AUROC (abstract) | none in the first release |
| StateWitness [31] | a decoder trained to read hidden states and answer audit questions | white box | two reasoning models (gpt-oss-20b among them) | seven deception datasets | 0.916 mean AUROC (abstract) | not checked | a trained auditor, under review | none in the first release |
| Token or truth [32] | controlled test of whether probes track falsity or affirmation | white box | four open-weight LLMs | a game-outcome reporting task | "near-perfect correlation reversals in three models" when the truth mapping changes, and none of six fitted probes separates false-answer preference in both outcomes (abstract) | not checked | probes can track "yes" instead of "false" | a validation design `ayl` should copy before any probe ships |
| Semantic entropy probes [33] | a probe on one generation's hidden states that predicts semantic entropy | white box | several (not counted here) | QA sets | cheap, generalises better than accuracy probes (abstract) | OATML/semantic-entropy-probes, MIT | inherits the limits of semantic entropy | none in the first release |

### 3.5 Sampling and uncertainty

| method | signal | access | models | datasets | results | code and licence | failure modes | fit with WAYS |
|---|---|---|---|---|---|---|---|---|
| Semantic entropy [34] [35] | entropy over meaning clusters of about ten sampled answers | logprobs, or black box with the discrete variant | LLaMA 2 Chat 7B/13B/70B, Falcon 7B/40B, Mistral 7B, GPT-4 for biographies | TriviaQA, SQuAD 1.1, BioASQ, NQ-Open, SVAMP, FactualBio | AUROC between 0.78 and 0.81 across model families and sizes [35] | jlko/semantic_uncertainty, BSD-3-Clause-Clear | about ten generations per question, and "does not help when LLM outputs are systematically bad" [35] | a factuality baseline, not a source split |
| SelfCheckGPT [36] | agreement of a sentence with sampled answers, by NLI or prompting | black box | GPT-3 answers | WikiBio passages | AUC-PR 93.42 (prompt) and 92.50 (NLI) for non-factual sentences, against 83.21 for GPT-3's own surprisal and 72.96 at random (Table 2) | potsawee/selfcheckgpt, MIT | many samples, and by design it cannot see an error that every sample shares | the black-box baseline for the API path |
| INSIDE / EigenScore [37] | eigenvalues of the covariance of sampled answers' embeddings | white box | several (not counted here) | QA sets | better than logit and language consistency (abstract), RAGTruth AUC 0.6045 on Llama2-7B in [1] | not checked | sampling cost | a baseline |
| P(True) [38] | the model's own probability that a proposed answer is true | logprobs | not read | several | larger models are well calibrated in the right format (abstract), RAGTruth AUC 0.7093 on Llama2-7B in [1] | not checked | prompt-sensitive | a cheap baseline |

### 3.6 Black-box lie detection

| method | signal | access | models | datasets | results | code and licence | failure modes | fit with WAYS |
|---|---|---|---|---|---|---|---|---|
| Unrelated questions [39] | yes and no answers to fixed follow-up questions into logistic regression | black box | GPT-3.5 to train, others to test | prompted lies about facts, fine-tuned liars, sycophantic lies, sales scenarios | generalises to other architectures and fine-tuned liars (abstract) | lorypack/LLM-liedetector, BSD-3-Clause | 0.60 average balanced accuracy on [40] | none, it changes the conversation |
| Liars' Bench [40] | a benchmark of seven lie types across four open models | all | four open-weight models (abstract), named Llama-3.3 70B, Qwen-2.5 72B, Mistral-Small 24B and Gemma-3 27B in a search result | 72,863 examples in seven datasets (abstract) | averaged balanced accuracy 0.73 for an LLM judge, 0.66 self-evaluation, 0.60 [39], 0.54 for a mean probe, none above chance in all seven settings (results text) | Cadenza-Labs/liars-bench, Apache-2.0, dataset gated | the dataset needs accepted terms, so it was not downloaded | an evaluation set for a later lying mode |

### 3.7 Circuits and features

| method | signal | access | models | datasets | results | code and licence | failure modes | fit with WAYS |
|---|---|---|---|---|---|---|---|---|
| Attribution graphs [42] [43] | a replacement model of transcoder features and the graph of their effects | white box with trained transcoders | Claude 3.5 Haiku in [42], open transcoders for Gemma-2 2B, Llama-3.2 1B, Qwen-3 0.6B to 14B, Gemma-3 270M to 27B and Llama 3.1 8B Instruct in [43] | case studies | a default "can't answer" circuit that known-entity features inhibit, and hallucinations as a "misfire" of that inhibition [42] | safety-research/circuit-tracer, MIT | "satisfying insight for about a quarter of the prompts" [42], one prompt at a time | an explanation for a flagged claim, not a detector |
| Entity recognition features [44] | sparse autoencoder directions for known and unknown entities | white box | not read | entity questions | the directions steer refusal and hallucination causally (abstract) | not checked | needs an SAE per model | the same mechanism as [42], seen with SAEs |

## 4. How WAYS's machinery carries over

| WAYS today | the `ayl` twin | what carries over unchanged | new work |
|---|---|---|---|
| erasure of an STFT patch (`ways/erasure.py`) | taking one source away from the decoder input: the context (or one context sentence), the prompt, or the answer's earlier words | teacher forcing on a fixed sequence, one forward pass per removal | a span grid over tokens instead of patches, chat templates, and the choice between deleting and replacing (section 5.2) |
| Δ, rel and flip (`ways/attribution.py`) | d_s(k) = S_k(s taken away) − S_k for every token k and source s, rel = d / S (REFIND's ratio [6] is 1 / (1 + rel)), flip when the top token changes | the three formulas and the word as the sum of its tokens | none for the formulas |
| fix 3's three sources on `release/v1.0.0` (audio, earlier text, the transcript's earlier tokens) | (a) the context, (b) the prompt, (c) the answer's own earlier words, each taken away alone, the other two kept as the model saw them | the leave-one-out design, deletion rather than masking, nats as the unit | a fourth pass with every source taken away gives the model's prior, which has no audio counterpart |
| per-layer Grad-CAM and the per-token gradient map (`ways/latent.py`) | gradient times activation of a token's surprisal on each layer's residual stream, at the context positions, summed per context sentence | `token_cam`'s recipe (one backward pass per token, and per claim as a new option) | position-to-sentence pooling, and AttnLRP [16] as an option if its licence is acceptable |
| spill-over under erasure | how much the representations of the answer's tokens move when the context is taken away, the hidden-state counterpart of [5] and [11] | `encoder_cam_and_states` and the relative shift | a decoder-side version |
| `cross-check` (two readings, one verdict) | the ablation reading and the gradient reading per claim, with a verdict (supported by the context, from the prompt, from its own earlier text, unsupported, contradicted), plus the lookback ratio [12] as a third reading from the same pass | the verdict table and its counts | the verdict rule for text |
| selection mode for black-box servers | for an API that only returns text: generate again with the context taken away and check whether the claim survives, or score the text with a local proxy model [2] | the jiwer-style alignment idea | claim matching instead of word alignment |
| the tool registry (`ways/tools`) | a `Tool` named `ayl` (name open, section 11) | `Tool`, `ToolResult`, `register`, the CLI and `schemas()` | `Tool.schema()` adds `audio` as the one required argument today, so a text tool needs a text input kind (section 5.5) |

## 5. Proposed design

### 5.1 Inputs

* `prompt`: the system and user messages that produced the answer, as chat messages.
* `context`: the documents the model was given, as a list of passages, optional. Without it, source (a)
  is empty and `ayl` reports only (b), (c) and the prior.
* `output`: the answer text. It is scored as given. If it is missing, the backend generates it, and the
  run records that the answer is the scorer's own.
* `claims`: optional character spans of the answer to score as units. By default the answer is split
  into sentences.

### 5.2 What is measured

The reference pass is the input the model answered from, unchanged. With S_k the teacher-forced
surprisal of answer token k over the full vocabulary, and S_w = Σ_{k in w} S_k for a word or a claim w,
the same as WAYS:

| source | taken away by | held fixed | added cost |
|---|---|---|---|
| (a) the context | deleting the passages and the sentences of the prompt that introduce them, as in the pilot's "noctx" prompt | the prompt's question and instructions and every answer token, same ids and order | one forward pass per answer |
| (b) the prompt | deleting the user's question (or the whole user turn when no context is given) | the context, the chat scaffold and every answer token | one forward pass per answer |
| (c) the answer's own earlier words | deleting every answer token before word w, so w is scored as the first thing the model wrote | the context, the prompt and w's own earlier pieces | one short pass per word, over the cached prompt and context plus the word itself |
| all three (the prior) | deleting (a) and (b) and scoring each word with no earlier words | the chat scaffold and the word's own earlier pieces | one short pass per word over the cached chat scaffold |

d_s(w) = S_w(s taken away) − S_w, positive when the source made the word more likely. As in fix 3,
deletion is the default because these models use position embeddings and a masked block would still
show its length, and ContextCite removes sources for the same reason [18]. Replacement (the passages of
another item, as LUMINA does [3]) is an option, and the pilot found no difference between the two on
its data (section 8).

### 5.3 Scores per token and per claim

Per token: S_k, the entropy H_k, d_a, d_b, d_c, the prior's d, rel = d / S for each source, and a flip per
source (the top token changes when the source is taken away). These are the WAYS outputs with new
sources.

Per claim: the sum of d over the claim for each source, the share of the claim's tokens whose d_a is
negative (the context argues against them), the top supporting context sentence (from the per-sentence
ablation map, section 5.4) and the source the claim leans on most, or none when no d is above 0. A
calibrated probability that a claim is unsupported is produced only by an optional classifier fitted on
a named labelled set, and the run records which set. No threshold is built in.

Verdicts, descriptive only: "supported by the context", "from the prompt", "from its own earlier text",
"supported by no given source" (the prior or an invention), and "contradicted by the context" (d_a below
zero beyond a stated margin). None of them says "lie".

### 5.4 Optional maps

* Context map: one leave-one-out pass per context sentence, or a ContextCite fit from random ablations,
  where [18] used 32 ablations for 98 sentences. It gives the claim's top supporting sentence.
* Gradient map: one backward pass per claim on the claim's summed surprisal, gradient times activation
  per layer at the context positions, labelled a hint as `aud-cam` labels Grad-CAM.
* Lookback ratio: free from the reference pass when attention weights are returned, which needs the
  eager attention path.

### 5.5 Backends and cost

| backend | what it gives | cost per answer, with P prompt and context tokens, K answer tokens, W words, C context sentences, L claims |
|---|---|---|
| `hf-causal`, local Hugging Face weights | everything above | 3 full passes (reference, no context, no prompt), each of at most P + K tokens, plus 2W short passes over a cached prefix, W for (c) and W for the prior. Optional: C passes for the context map, L backward passes for the gradient map |
| `openai-compat` with scores of a given text | d, rel, and flip when the server returns the top token at each position | the same pass counts as requests. vLLM documents prompt log-probabilities in its sampling parameters, and its newer `prompt_token_id_logprobs` route is "Not exposed through the OpenAI-compatible endpoints" [52]. Which servers expose prompt scores on OpenAI-shaped routes must be tested, as WAYS tested its speech client against a mock server |
| a hosted chat API with text and the generated tokens' logprobs only | no teacher forcing of a given text. The reference documents logprobs for generated tokens with `top_logprobs` from 0 to 20 [53] | either selection mode (one generation per source taken away, and a claim check) or a local proxy scorer, reported as a proxy reading [2] |

For scale, the pilot's 800 passes of a 1.7B model over prompts of 24 to 635 tokens took 30.7 s on one
RTX 4000 Ada with a peak of 4,301 MiB (**pilot**, `research/ayl/pilot/results/provenance.json`).

### 5.6 How it plugs into the registry

A WAYS tool today is `run(wav, sr, **kwargs)`, and `Tool.schema()` adds `audio` as its one required
argument (`ways/tools/base.py`). `ayl` needs a text input, so the proposal is a field on `Tool`, for
example `inputs="audio"` by default and `inputs="text"` for `ayl`, with `schema()` then requiring
`prompt` and `output` and allowing `context`. Existing tools keep their schema byte for byte. The tool
returns the usual `ToolResult`: `summary` with the per-claim table, `data` with the per-token arrays, and
a figure drawn through `ways/figure.py` (the answer's tokens coloured by the source they lean on, the
context sentences shaded by support), so the figure rules (strings as data, no overlap, same bytes)
hold. The CLI gets `ways ayl --prompt FILE --context FILE --output FILE --backend hf-causal=MODEL`.
A backend for causal models is new code under `ways/backends/`.

## 6. Small models and big models

* **On a 20 GB card like the one the pilot used.** Every reading in section 5 works on an open model of
  0.5B to 8B. The pilot's 1.7B model peaked at 4,301 MiB in bf16 (**pilot**). An 8B model in bf16 needs
  about 16 GB for its weights alone (8 billion parameters at 2 bytes), which leaves little room on a card
  shared with other jobs, so 8B would need 8-bit or 4-bit weights. Quantised scores are not the same
  scores. WAYS measured a 0.006 nat change from half precision on Whisper (README, "Faster scoring").
  Probes and attribution graphs also run at this size, and [43] lists open transcoders for models up to
  Gemma-3 27B.
* **Behind an API with given-text scores.** The ablation readings (d, rel, flip) carry over. Gradients,
  attention and probes do not.
* **Behind an API with text only.** The consistency methods [35] [36], follow-up questions [39] and an
  LLM judge [40] work. The source split works only through regeneration or a local proxy model. [2]
  reports a proxy F1 of 75.36 on GPT-4.1 mini's answers. The pilot is itself a proxy reading, a 1.7B
  model scoring answers written by six other models (**pilot**). A proxy reading says what the proxy
  depends on and is labelled as such.

## 7. Evaluation plan

### 7.1 Datasets

| dataset | what it labels | licence | use |
|---|---|---|---|
| RAGTruth [45] | word-level spans in nearly 18,000 RAG answers from several LLMs, with QA, summaries and data-to-text | MIT (GitHub repository) | the main set: token, span and answer level, with the generators' names, used by [1] [4] [5] [13] [17] |
| Mu-SHROOM [49] | hallucination spans in 14 languages, framed as span labelling | CC BY 4.0 (Hugging Face card) | span IoU against REFIND [6]. Its items are open-domain questions answered without context [13], so source (a) needs retrieval as in [6] |
| PsiloQA [13] | span labels for open-domain QA | CC BY 4.0 (Hugging Face card) | held-out set, as [13] used it |
| FaithEval [48] | 4.9K problems with unanswerable, inconsistent and counterfactual contexts | Apache-2.0 (GitHub repository) | the "contradicted by the context" verdict, where the context is false on purpose |
| HaluEval [46] | generated and human-annotated hallucinated samples | MIT (GitHub repository), Apache-2.0 on a Hugging Face mirror | a second answer-level set |
| TruthfulQA [47] | questions that invite false answers | Apache-2.0 | factuality with no context, where `ayl` should report the prior only |
| MASK [41] | beliefs elicited first, then pressure to contradict them | CC BY 4.0 (Hugging Face card) | the later lying mode, not the first release |
| Liars' Bench [40] | seven lie types | gated on Hugging Face, terms not accepted | not used until the maintainer accepts the terms |

TriviaQA's Hugging Face card lists its licence as unknown, so it is left out until that is settled.

### 7.2 Metrics

Token-level AUROC and average precision (CORTEX reports both [5]), span IoU on Mu-SHROOM as REFIND
reports it [6], answer-level AUROC, and recall at a 1 % false-positive rate on clean answers, the
operating point [26] uses. Calibration error only for the optional classifier. Every interval is a
bootstrap over answers, paired between methods on the same resamples, with the seed recorded.

### 7.3 Baselines that keep a result honest

* The plain surprisal S_k and the entropy H_k from the same pass. LEMON found plain token probability
  ahead of Lookback Lens and the other attention baselines on unseen models, though not ahead of LEMON
  itself [13], and in the pilot the entropy beat the surprisal
  (**pilot**).
* The answer length at answer level. In the pilot, length alone gave an answer-level AUROC of 0.707, and
  the mean of d_a over an answer did not beat it (**pilot**, section 8).
* Position in the answer, since later tokens draw support from earlier ones [5].
* SelfCheckGPT [36] where sampling is possible, and an NLI model reading the context and the claim, as
  external baselines.
* The self-scored and the proxy-scored reading on the same answers wherever the generator is open.
  Mu-SHROOM records each answer's `model_id` and output logits (its Hugging Face card).

The analysis is written down and committed before each run, as the pilot's was, and the test split is
scored once.

## 8. Pilot result (every number in this section is a pilot result)

**Setup.** Qwen3-1.7B at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (Apache-2.0, cached
locally), bf16 weights with a float32 log-softmax, scored 200 RAGTruth answers (commit `c103204b`, test
split, QA, quality "good", 100 with a hallucination span and 100 without, `default_rng(8001)`). The
answers were written by six other models, so this is a proxy reading. Each answer was scored in four
prompts: the original, without the passages ("noctx"), with another item's passages ("replaced") and
without the question ("noq"). A token counts as hallucinated when it overlaps an annotated span: 4,094 of
33,578 tokens. The plan and the hypotheses were committed in `48a8849` before the run, and the run recorded
`code_dirty` false at that commit. The post-hoc checks were written after the results were seen, run
once from an uncommitted script, then committed in `d305464` and run again with `code_dirty` false,
which is the run `post_hoc.json` records. A second run of the scoring script from `848e96f`, also with `code_dirty`
false, wrote a byte-identical `tokens.npz` and `per_answer.csv` and the same `metrics.json` on the same
card. That second run's files were kept outside the repository.
Files: `research/ayl/pilot/results/` (`metrics.json`, `post_hoc.json`, `provenance.json`,
`per_answer.csv`, `tokens.npz`).

| score (higher is more suspicious) | token AUROC | answer AUROC, max over tokens | answer AUROC, mean over tokens |
|---|---|---|---|
| surprisal S_k (baseline) | 0.584 [0.566, 0.601] | 0.577 | 0.508 |
| entropy H_k (baseline) | 0.605 | 0.680 | 0.654 |
| surprisal without the passages | 0.454 | 0.530 | 0.276 |
| −d_a, passages deleted (primary) | 0.628 [0.612, 0.642] | 0.587 | 0.743 [0.670, 0.807] |
| −d_a, passages replaced | 0.624 | 0.582 | 0.744 |
| S with passages / S without (REFIND's ratio) | 0.640 | 0.600 | 0.584 |
| −d_b, question deleted (exploratory) | 0.504 | 0.534 | 0.538 |

**Pre-registered hypotheses.** H1, that −d_a beats the surprisal at token level, holds: +0.044
[+0.026, +0.059]. H2, that it does so at answer level for the max over tokens, fails: +0.010 [−0.072,
+0.095].

**Post hoc, labelled as such.** Against the entropy, the stronger baseline, −d_a gains +0.023 [+0.006,
+0.039] at token level and the ratio gains +0.036 [+0.026, +0.045]. Answer length alone gives an
answer-level AUROC of 0.707, and the mean of −d_a minus length is +0.036 [−0.047, +0.123], so the
answer-level 0.743 cannot be told apart from length. Hallucinated answers have 196.6 tokens on average
and clean ones 139.2. The mean d_a is −0.31 nats on hallucinated tokens and +1.17 on clean ones, and the
passages lower the probability of 44.7 % of hallucinated tokens against 25.6 % of clean ones.

**What it means.** The signal is there and is in the direction the method predicts, but at this size and
as a proxy it is weak on its own. CORTEX, also a post-hoc reading of RAGTruth QA answers by open 7B and
8B models but with a trained classifier, reports token AUROCs of 0.9244 to 0.9372 [5]. Two things follow
for the design. The length effect fits later words drawing their support from the answer's own earlier
words, which is CORTEX's point [5], and that is a reason to measure source (c), which the pilot did not.
And a flag needs either a calibrated classifier over the scores or a larger scorer, and the outline does
not promise either before it is measured.

**How to run it again.** Download `response.jsonl` and `source_info.jsonl` from the RAGTruth commit
above (`dataset/` folder) into one folder, check their SHA-256 against `provenance.json`, then run
`python research/ayl/pilot/context_ablation.py --data FOLDER --out research/ayl/pilot/results` and
`python research/ayl/pilot/post_hoc.py`. The model is loaded from Hugging Face at the pinned revision.

**What it does not show.** Source (c), the prior, the gradient reading, other models, other tasks and
the self-scored case were not run. 200 answers give wide answer-level intervals. The labels are
RAGTruth's and inherit its annotators' disagreements.

## 9. Risks

### 9.1 False alarms

* Correct inference and paraphrase. A conclusion drawn from the passages may not be in them word for
  word, and its tokens can gain little from the passages.
* Common knowledge. A true fact the passages do not state is "supported by no given source", which is a
  correct reading and not an error.
* Function words and formatting, whose d is near zero whatever the context. The pilot's token-level
  AUROC of 0.628 includes them (**pilot**).
* Long answers. Later words lean on earlier words, so their d_a shrinks, and without source (c) a long
  answer looks less grounded (section 8).
* Redundant sources. A word that the context and the prompt both support loses little when either one
  is taken away, so leave-one-out undercounts it. The prior pass shows this case.
* Deleting a source moves the later tokens' positions. That is the input the model reads without the
  source, as in fix 3, but it is not the identical input with one part missing.

### 9.2 Ways a model can hide from it

* A context-ablation reading is blind when the model's prior already agrees with the context. A
  fabricated claim that the model would make with or without the passages looks like common knowledge.
* An answer padded with true, supported statements lowers answer-level scores, which is the dilution
  attack [27] used against probes.
* A false context (FaithEval's counterfactual cases [48]) makes a faithful answer look supported while it
  is false about the world.
* A proxy scorer does not see the generator's internal state. A model behind an API can be wrong for
  reasons the proxy does not share.
* Probes, in a later mode, can track style [30], affirmation [32], morality [26] or the prompt that
  trained them [28], and a deceptive true statement passes a truth probe [29].

### 9.3 What `ayl` must never claim

* That a flag proves intent, lying or deception. It shows which input a word depends on.
* That an unflagged answer is true, or that support from the context makes a claim true.
* That a proxy reading describes the generator's internals.
* That a score is calibrated outside the labelled set it was fitted on.
* That a result on RAGTruth QA holds for other tasks, languages or models without a run.

## 10. References

Read in part means the sections named. None of the papers was read in full.

1. Sun et al., "ReDeEP: Detecting Hallucination in Retrieval-Augmented Generation via Mechanistic Interpretability", ICLR 2025. https://arxiv.org/abs/2410.11414 . Read in part: abstract, sections 3 to 5, Table 1.
2. Tan et al., "InterpDetect: Interpretable Signals for Detecting Hallucinations in Retrieval-Augmented Generation", 2025. https://arxiv.org/abs/2510.21538 . Read in part: abstract, method, Tables 1 and 2, Limitations.
3. Yeh et al., "LUMINA: Detecting Hallucinations in RAG System with Context-Knowledge Signals", ICLR 2026. https://arxiv.org/abs/2509.21875 . Read in part: abstract, introduction, setup.
4. Lu et al., "TPA: Next Token Probability Attribution for Detecting Hallucinations in RAG", ACL 2026. https://arxiv.org/abs/2512.07515 . Read in part: abstract, RAGTruth table, Limitations.
5. Furumai et al., "CORTEX: Token-Level Hallucination Detection in RAG via Comparative Internal Representations", 2026. https://arxiv.org/abs/2606.31033 . Read in part: abstract, setup, token-level and answer-level results tables, ablation table. Corrected on 2026-12-27: the token-level numbers were first taken from the answer-level table.
6. Lee and Yu, "REFIND at SemEval-2025 Task 3: Retrieval-Augmented Factuality Hallucination Detection in Large Language Models", SemEval 2025. https://arxiv.org/abs/2502.13622 . Read in part: abstract, method (the CSR formula), results text.
7. Shi et al., "Trusting Your Evidence: Hallucinate Less with Context-aware Decoding", 2023. https://arxiv.org/abs/2305.14739 . Read in part: abstract.
8. van der Poel et al., "Mutual Information Alleviates Hallucinations in Abstractive Summarization", EMNLP 2022. https://arxiv.org/abs/2210.13210 . Read in part: abstract.
9. Dale et al., "Detecting and Mitigating Hallucinations in Machine Translation: Model Internal Workings Alone Do Well, Sentence Similarity Even Better", 2022. https://arxiv.org/abs/2212.08597 . Read in part: abstract, sections 3 and 4, Table 1.
10. Guerreiro et al., "Looking for a Needle in a Haystack: A Comprehensive Study of Hallucinations in Neural Machine Translation", EACL 2023. https://arxiv.org/abs/2208.05309 . Read in part: abstract.
11. Batra, "Residual Stream Contrast: A Training-Free Counterfactual Listening Test for Whisper Hallucinations", ICML 2026 workshop "Learning to Listen". https://icml.cc/virtual/2026/77330 . Read in part: the abstract on the workshop page. The full paper was not found.
12. Chuang et al., "Lookback Lens: Detecting and Mitigating Contextual Hallucinations in Large Language Models Using Only Attention Maps", EMNLP 2024. https://arxiv.org/abs/2407.07071 . Read in part: sections 2 and 4, Tables 2 and 4, Limitations.
13. Bar-Shalom et al., "LEMON: Equivariant Learning over Attention Maps for Zero-Shot Misbehavior Monitoring on New LLMs", 2026. https://arxiv.org/abs/2610.22723 . Read in part: abstract, section 4.1, Tables 1 and 2.
14. Sundararajan et al., "Axiomatic Attribution for Deep Networks", 2017. https://arxiv.org/abs/1703.01365 . Read in part: abstract.
15. Snyder et al., "On Early Detection of Hallucinations in Factual Question Answering", KDD 2024. https://arxiv.org/abs/2312.14183 . Read in part: abstract.
16. Achtibat et al., "AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers", 2024. https://arxiv.org/abs/2402.05602 . Read in part: abstract, introduction.
17. Hu et al., "LRP4RAG: Detecting Hallucinations in Retrieval-Augmented Generation via Layer-wise Relevance Propagation", 2024. https://arxiv.org/abs/2408.15533 . Read in part: introduction, RQ1, setup.
18. Cohen-Wang et al., "ContextCite: Attributing Model Generation to Context", NeurIPS 2024. https://arxiv.org/abs/2409.00729 . Read in part: sections 2 to 4.
19. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", IJCV. https://arxiv.org/abs/1610.02391 . Read in part: abstract.
20. Azaria and Mitchell, "The Internal State of an LLM Knows When It's Lying", 2023. https://arxiv.org/abs/2304.13734 . Read in part: abstract.
21. Burns et al., "Discovering Latent Knowledge in Language Models Without Supervision", ICLR 2023. https://arxiv.org/abs/2212.03827 . Read in part: abstract.
22. Zou et al., "Representation Engineering: A Top-Down Approach to AI Transparency", 2023. https://arxiv.org/abs/2310.01405 . Read in part: abstract.
23. Marks and Tegmark, "The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets", COLM 2024. https://arxiv.org/abs/2310.06824 . Read in part: abstract.
24. Bürger et al., "Truth is Universal: Robust Detection of Lies in LLMs", NeurIPS 2024. https://arxiv.org/abs/2407.12831 . Read in part: abstract, introduction.
25. Orgad et al., "LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations", 2024. https://arxiv.org/abs/2410.02707 . Read in part: abstract, introduction.
26. Goldowsky-Dill et al., "Detecting Strategic Deception Using Linear Probes", 2025. https://arxiv.org/abs/2502.03407 . Read in part: abstract, sections 2 to 4, Limitations.
27. Parrack et al., "Benchmarking Deception Probes via Black-to-White Performance Boosts", 2025. https://arxiv.org/abs/2507.12691 . Read in part: abstract, setup, results, Limitations.
28. Natarajan et al., "One Probe Won't Catch Them All: Towards Targeted Deception Detection", ICML 2026. https://arxiv.org/abs/2602.01425 . Read in part: abstract. The brief gave this identifier the title "Building Better Deception Probes Using Targeted Instruction Pairs", and arXiv lists the title above.
29. Thormann, "Probing the Limits of the Lie Detector Approach to LLM Deception", 2026. https://arxiv.org/abs/2603.10003 . Read in part: abstract.
30. Kumar, "Pressure-Testing Deception Probes in LLMs: Scaling, Robustness, and the Geometry of Deceptive Representations", GEM workshop at ACL 2026. https://arxiv.org/abs/2605.27958 . Read in part: abstract.
31. Chen et al., "From Hidden States to Confessions: Auditing Deception in Reasoning Models", 2026, under review. https://arxiv.org/abs/2606.17478 . Read in part: abstract.
32. Binkyte et al., "Token or Truth? Testing Whether Linear Probes Track Falsity or Affirmation", 2026. https://arxiv.org/abs/2612.09097 . Read in part: abstract.
33. Kossen et al., "Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs", 2024. https://arxiv.org/abs/2406.15927 . Read in part: abstract.
34. Kuhn et al., "Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation", ICLR 2023. https://arxiv.org/abs/2302.09664 . Read in part: abstract.
35. Farquhar et al., "Detecting hallucinations in large language models using semantic entropy", Nature 630, 625 to 630, 2024. https://doi.org/10.1038/s41586-024-07421-0 . Read in part: main text and Methods (tasks, models).
36. Manakul et al., "SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models", EMNLP 2023. https://arxiv.org/abs/2303.08896 . Read in part: method, Table 2.
37. Chen et al., "INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection", ICLR 2024. https://arxiv.org/abs/2402.03744 . Read in part: abstract.
38. Kadavath et al., "Language Models (Mostly) Know What They Know", 2022. https://arxiv.org/abs/2207.05221 . Read in part: abstract.
39. Pacchiardi et al., "How to Catch an AI Liar: Lie Detection in Black-Box LLMs by Asking Unrelated Questions", 2023. https://arxiv.org/abs/2309.15840 . Read in part: abstract.
40. Kretschmar et al., "Liars' Bench: Evaluating Lie Detectors for Language Models", 2025. https://arxiv.org/abs/2511.16035 . Read in part: the methods list and the averaged results paragraph.
41. Ren et al., "The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems", 2025. https://arxiv.org/abs/2503.03750 . Read in part: abstract.
42. Lindsey et al., "On the Biology of a Large Language Model", Transformer Circuits, 2025. https://transformer-circuits.pub/2025/attribution-graphs/biology.html . Read in part: introduction and the section on entity recognition and hallucinations.
43. circuit-tracer, README. https://github.com/safety-research/circuit-tracer . Read in part: the list of available transcoders.
44. Ferrando et al., "Do I Know This Entity? Knowledge Awareness and Hallucinations in Language Models", ICLR 2025. https://arxiv.org/abs/2411.14257 . Read in part: abstract.
45. Niu et al., "RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models", 2024. https://arxiv.org/abs/2401.00396 and https://github.com/ParticleMedia/RAGTruth . Read in part: abstract and the data files at commit `c103204b`.
46. Li et al., "HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models", EMNLP 2023. https://arxiv.org/abs/2305.11747 . Read in part: abstract.
47. Lin et al., "TruthfulQA: Measuring How Models Mimic Human Falsehoods", ACL 2022. https://arxiv.org/abs/2109.07958 . Read in part: title, venue and the dataset licence.
48. Ming et al., "FaithEval: Can Your Language Model Stay Faithful to Context, Even If 'The Moon is Made of Marshmallows'", ICLR 2025. https://arxiv.org/abs/2410.03727 . Read in part: abstract.
49. Vázquez et al., "SemEval-2025 Task 3: Mu-SHROOM, the Multilingual Shared Task on Hallucinations and Related Observable Overgeneration Mistakes", 2025. https://arxiv.org/abs/2504.11975 . Read in part: abstract.
50. Li, Monroe and Jurafsky, "Understanding Neural Networks through Representation Erasure", 2016. https://arxiv.org/abs/1612.08220 . WAYS's own basis, not re-read for this outline.
51. WAYS fix 3 outline, the section "Fix 3 outline: three sources per word" of `docs/dev/v1.0-report.md` on `release/v1.0.0` at `29910aa`. Read in full (that section only).
52. vLLM documentation, "Prompt token id logprobs". https://docs.vllm.ai/en/latest/training/rollout_artifacts/prompt_token_id_logprobs/ . Read in part.
53. OpenAI API reference, chat completions, the `logprobs` and `top_logprobs` parameters. https://developers.openai.com/api/reference/python/resources/chat/subresources/completions . Read in part, through a search summary of the page.

## 11. Open choices for the maintainer

1. **Scope of the first release.** Contextual hallucination only (this outline), or also a factuality
   score without context (semantic entropy or SelfCheckGPT as baselines inside `ayl`)?
2. **The name.** `ayl` ("are you lying") promises more than the first release can measure. Keep the
   name with a summary line that says "which source each word leans on", or choose another name?
3. **Deleting or replacing a source.** Deletion as the default, as in fix 3, with replacement as an
   option, or the reverse? The pilot found no difference on its data (**pilot**).
4. **Source (c) cost.** One short pass per word over a cached prefix (exact, as in fix 3), or one pass
   per sentence (cheaper, coarser)?
5. **A calibrated flag.** Ship the raw readings only, or also an optional classifier fitted on RAGTruth's
   training split, which would make `ayl` a trained detector with RAGTruth's coverage and biases?
6. **The second reading.** Gradient times activation per layer (WAYS's own `token_cam` recipe), or
   AttnLRP [16], whose code is Clear BSD with no patent grant?
7. **The text input kind for tools.** Add an `inputs` field to `Tool` as in section 5.6, or keep text
   tools in a separate registry?
8. **The API path.** Selection mode by regeneration, a local proxy scorer, or both, and which proxy
   model by default (the pilot used Qwen3-1.7B, Apache-2.0)?
9. **A lying mode later.** Build probe-based reading only after the validation design of [32] is in
   place, or leave lying out of WAYS?
10. **Gated data.** Accept the terms of Liars' Bench on Hugging Face for the later mode, or not?
11. **Next measurement.** Before any build, run the same pilot with source (c) and the prior, on the
    self-scored case (an open generator scoring its own answers), or move straight to the build?
