# Reference verification

Checked 2026-12-25. Each entry gives the full citation, the canonical URL, how much was read, the claim with a verbatim quote and its section, and any discrepancy. Primary sources were downloaded and read as text (arXiv PDFs, proceedings PDFs, GitHub raw files, the Hugging Face API). DOIs were resolved through Crossref.

Status key: **Verified** means the citation details and the claim both hold. **Verified with discrepancy** means the claim holds but something in the citation or the section pointers needs fixing. **Not read** means the primary text could not be reached.

---

## 1. Koenecke et al. 2024, Careless Whisper

**Citation.** Allison Koenecke, Anna Seo Gyeong Choi, Katelyn X. Mei, Hilke Schellmann, Mona Sloane. Careless Whisper: Speech-to-Text Hallucination Harms. In *Proceedings of the 2024 ACM Conference on Fairness, Accountability, and Transparency (FAccT '24)*, pp. 1672–1681, Rio de Janeiro, Brazil, 2024. doi:10.1145/3630106.3658996. arXiv:2402.08021.

**Canonical URL.** https://doi.org/10.1145/3630106.3658996 (arXiv: https://arxiv.org/abs/2402.08021)

**Read.** In part: Abstract, Sections 1–2.3, Section 4 (4.1 and 4.2 in full), Table 2 caption, Figure 3 caption and footnotes 7–9 (arXiv v2, which carries the FAccT '24 reference block).

**Claim.** Whisper hallucinations are associated with longer non-vocal durations / pauses. **Supported, as an association.**

> "We find that hallucinations disproportionately occur for individuals who speak with longer shares of non-vocal durations—a common symptom of aphasia." (Abstract)

> "Our second hypothesis regards the types of speech being uttered: specifically, longer pauses in spoken speech (thereby, with longer periods of background noise in the audio file) could result in more hallucinations due to Whisper being seeded by noise rather than speech." (Section 4.2)

> "Audio files yielding hallucinations tended to have higher non-vocal shares of durations (29% versus 26% of total durations)." (Section 4.2)

> "By fitting a logistic regression conditioned on speaker demographics and audio segment attributes, we find that speech with longer non-vocal periods in an audio recording, and speech with more words, tend to result in a significantly higher likelihood of a hallucinated Whisper transcription." (Table 2 caption, Section 4.2)

**Discrepancies and caveats.**
- The evidence is correlational (group comparison plus logistic regression). The paper states it as a hypothesis "consistent with" the data, not a causal finding. Write "associated with", not "caused by".
- The raw difference in non-vocal share between hallucinated and non-hallucinated files is small (29% vs 26%); the stronger split is aphasia vs control (41% vs 15%).
- The study used OpenAI's hosted Whisper API in 2023 (Section 2.3: "We ran AphasiaBank audio segments through the Whisper API"), on sentence-level segments, not a local open-weight checkpoint or long-form audio.

---

## 2. Adebayo et al. 2018, Sanity Checks for Saliency Maps

**Citation.** Julius Adebayo, Justin Gilmer, Michael Muelly, Ian Goodfellow, Moritz Hardt, Been Kim. Sanity Checks for Saliency Maps. In *Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*, pp. 9505–9515, 2018. arXiv:1810.03292.

**Canonical URL.** https://papers.nips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html (authors and pages confirmed from the proceedings metadata JSON; arXiv: https://arxiv.org/abs/1810.03292)

**Read.** **Read in full** (arXiv v3: main text, references, Appendices A–C, every figure caption). The NeurIPS 2018 proceedings PDF (main text only) was also read for Sections 1–5 and compared.

**Claims.** Protocol of the model parameter randomization test (cascading from the top, independent per layer), the similarity metrics, the pass/fail outcome, and the data randomization test. **All supported.** Full detail with quotes is in `paper/refs/adebayo-protocol.md`. Key definitions:

> "We conduct two kinds of randomization. First we randomly re-initialize all weights of the model both completely and in a cascading fashion. Second, we independently randomize a single layer at a time while keeping all others fixed. In both cases, we compare the resulting explanation from a network with random weights to the one obtained with the model's original weights." (Section 3)

> "In the cascading randomization, we randomize the weights of a model starting from the top layer, successively, all the way to the bottom layer." (Section 3.1)

> "More concretely, for each layer, we fix the weights of other layers to their original values, and randomize one layer at a time." (Section 3.2, arXiv v3)

> "we rely on the following metrics: Spearman rank correlation with absolute value (absolute value), Spearman rank correlation without absolute value (diverging), the structural similarity index (SSIM), and the Pearson correlation of the histogram of gradients (HOGs) derived from two maps." (Section 2.2)

> "The data randomization test compares a given saliency method applied to a model trained on a labeled data set with the method applied to the same model architecture but trained on a copy of the data set in which we randomly permuted all labels." (Section 1)

> "If the saliency method depends on the learned parameters of the model, we should expect its output to differ substantially between the two cases. Should the outputs be similar, however, we can infer that the saliency map is insensitive to properties of the model" (Section 1)

**Discrepancies.**
- There is **no numeric pass/fail threshold** in the paper. Pass means the explanation changes substantially; fail means it stays similar. Any threshold you use is your own.
- The NeurIPS 2018 version says Guided Backprop shows "no change regardless of model degradation" (Section 3.1). arXiv v3 corrects this after a bug: Guided Backprop is "invariant to higher layer weights" but changes once lower layers are randomised (Section 3.1, footnote 5). Cite v3 wording for Guided Backprop.
- SSIM and HOGs were computed only on ImageNet; the data randomization test was run only on MNIST and Fashion MNIST (Appendix B).

---

## 3. Grabisch and Roubens 1999, Shapley interaction index

**Citation.** Michel Grabisch, Marc Roubens. An axiomatic approach to the concept of interaction among players in cooperative games. *International Journal of Game Theory*, 28(4):547–565, 1999. doi:10.1007/s001820050125.

**Canonical URL.** https://doi.org/10.1007/s001820050125 (Crossref record confirms authors, title, journal, volume 28, issue 4, pages 547–565, year 1999)

**Read.** **Not read** (the primary text). The Springer page returned HTTP 503 during this check and the article is paywalled; no open copy was found. Checked again on 2026-12-26: Springer still answered 503, and Unpaywall lists the article as closed with no repository copy. The draft therefore cites the definition from Grabisch, Marichal and Roubens 2000 (section 17), which was read, and names this paper only as the axiomatisation. Read instead: the RePEc abstract of the article, and Section 1 of a later paper by the same two authors with Marichal, which restates the definition and attributes its axiomatisation to Grabisch and Roubens 1999: M. Grabisch, J.-L. Marichal, M. Roubens, "Equivalent representations of set functions", *Mathematics of Operations Research* 25(2):157–178, 2000 (author copy: https://ikojadin.perso.univ-pau.fr/kappalab/pub/GraMarRouMOR2000.pdf).

RePEc abstract of the 1999 paper (https://ideas.repec.org/a/spr/jogath/v28y1999i4p547-565.html):

> "An axiomatization of the interaction between the players of any coalition is given. It is based on three axioms: linearity, dummy and symmetry. These interaction indices extend the Banzhaf and Shapley values when using in addition two equivalent recursive axioms."

Third check, 2026-12-26 at 10:55: the 1998 working paper version (Université de Liège, GEMME 9818, 23 pages) is listed on RePEc with no download, so no open text of either version was found.

Definition as restated by Grabisch, Marichal and Roubens 2000, Section 1, Eq. (5):

> "The Shapley interaction index related to v, denoted I_Sh, is defined by I_Sh(S) := Σ_{T⊆N∖S} [(n − t − s)! t! / (n − s + 1)!] Σ_{L⊆S} (−1)^{s−l} v(L ∪ T), S ⊆ N." (transcribed from the PDF; lowercase letters are the sizes of the sets)

> "Note that the interaction indices I_B and I_Sh were axiomatically characterized by Grabisch and Roubens [9]." (Section 1)

**Claim.** I_ij = Σ_{S⊆N∖{i,j}} |S|!(n−|S|−2)!/(n−1)! [v(S∪{i,j}) − v(S∪{i}) − v(S∪{j}) + v(S)]. **Formula and normalisation confirmed (from the secondary source).** Setting the pair S = {i, j} (s = 2) in Eq. (5) and renaming the summation coalition T to S gives the weight |S|!(n−|S|−2)!/(n−1)!, and the inner alternating sum over L ⊆ {i, j} is exactly v(S∪{i,j}) − v(S∪{i}) − v(S∪{j}) + v(S). The weights sum to 1 over all S ⊆ N∖{i,j} (there are C(n−2, k) coalitions of size k, each weighted k!(n−k−2)!/(n−1)!, giving 1/(n−1) per size and n−1 sizes), so I_ij is a weighted average of the discrete second difference (my calculation).

**Discrepancies.**
- The pairwise index did not originate in this paper. The same authors write: "The origin of the idea is due to Murofushi and Soneda [15], who proposed an interaction index among a pair of criteria ... Later, Grabisch [8] generalized this index to any subset S" (GMR 2000, Section 1). Grabisch and Roubens 1999 is the axiomatisation. Consider citing Grabisch 1997 (*Fuzzy Sets and Systems* 92:167–189) alongside, or citing G&R 1999 "for the axiomatic characterisation".
- Because the 1999 text itself was not read, the equation number and exact notation inside that paper are not confirmed.

---

## 4. Shapley 1953

**Citation.** Lloyd S. Shapley. A value for n-person games. In H. W. Kuhn and A. W. Tucker (eds.), *Contributions to the Theory of Games, Volume II*, Annals of Mathematics Studies 28, pp. 307–317. Princeton University Press, Princeton, NJ, 1953. doi:10.1515/9781400881970-018.

**Canonical URL.** https://doi.org/10.1515/9781400881970-018

**Read.** **Read in full**, as RAND paper P-295 (L. S. Shapley, "A Value for n-Person Games", 18 March 1952, 15 pages, the report the 1953 chapter was published from), from RAND's own PDF (https://www.rand.org/content/dam/rand/pubs/papers/2021/P295.pdf, linked as `citation_pdf_url` from https://www.rand.org/pubs/papers/P295.html), read on 2026-12-26. The 1953 chapter text itself was not read, and its page range is from Crossref.

**Claim checked.** The draft's formula, φ_i = Σ_{T⊆N∖{i}} |T|!(|N|−|T|−1)!/|N|! [v(T∪{i}) − v(T)], is Shapley's Eq. (13), φ_i[v] = Σ_{S⊆N} γ_n(s)[v(S) − v(S−(i))] with γ_n(s) = (s−1)!(n−s)!/n! (Eq. (12); the extracted text drops the last "!", Eq. (11) shows it), after writing S = T ∪ {i}. The value is fixed by three axioms, symmetry, efficiency ("Σ_N φ_i[v] = v(N)") and additivity, and Lemma 1 gives φ_i = 0 for a player outside a carrier, which is the draft's null player. Shapley defines games as superadditive, but says the property is used once: "Only in this corollary have our results made use of the superadditive nature of the functions v" (Section 4, Corollary 1), so the formula and the axioms hold for the study's value function, which need not be superadditive.

**Status.** **Verified.** Crossref gives "17. A Value for n-Person Games", *Contributions to the Theory of Games (AM-28), Volume II*, Princeton University Press, 1953.

**Discrepancy.** Crossref lists the page range as 307–318; the standard citation (and Encyclopedia of Mathematics, Wikipedia) uses 307–317. Either is defensible; 307–317 is the usual form. "Annals of Mathematics Studies" is a book series, not the journal *Annals of Mathematics*. A 1952 RAND working paper of the same title (P-295) is a separate item.

---

## 5. Holm 1979

**Citation.** Sture Holm. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2):65–70, 1979.

**Canonical URL.** https://www.jstor.org/stable/4615733

**Read.** Citation details only (web bibliographic sources; JSTOR full text not accessed, and a third-party copy returned HTTP 403). No DOI exists for this article. Checked again on 2026-12-26 at 10:55: the same third-party copy still returned HTTP 403 through a second fetcher, so the paper stays unread.

**Status.** **Verified.** Volume 6, issue 2, pages 65–70, 1979, JSTOR stable ID 4615733, confirmed across several bibliographic sources.

---

## 6. Radford et al. 2023, Whisper

**Citation.** Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, Ilya Sutskever. Robust Speech Recognition via Large-Scale Weak Supervision. In *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*, PMLR 202:28492–28518, 2023. arXiv:2212.04356.

**Canonical URL.** https://proceedings.mlr.press/v202/radford23a.html (arXiv: https://arxiv.org/abs/2212.04356)

**Read.** In part: Sections 2.2, 2.3, 3.8, 4.5 and Table 7 in arXiv v1; Sections 2.2, 2.3 and Appendix A.1 with Table 5 in the PMLR (ICML) version.

**Claims and quotes.** **All three claims supported**, with a section-number discrepancy for the third.

Learned decoder position embeddings:

> "The decoder uses learned position embeddings and tied input-output token representations (Press & Wolf, 2017)." (Section 2.2, both versions; the encoder uses sinusoidal ones: "Sinusoidal position embeddings are then added to the output of the stem")

Conditioning on previous text, training side:

> "Since our decoder is an audio-conditional language model, we also train it to condition on the history of text of the transcript in the hope that it will learn to use longer-range text context to resolve ambiguous audio. Specifically, with some probability we add the transcript text preceding the current audio segment to the decoder's context." (Section 2.3, both versions)

Long-form heuristics, inference side:

> "We start with temperature 0, i.e. always selecting the tokens with the highest probability, and increase the temperature by 0.2 up to 1.0 when either the average log probability over the generated tokens is lower than −1 or the generated text has a gzip compression rate higher than 2.4. Providing the transcribed text from the preceding window as previous-text conditioning when the applied temperature is below 0.5 further improves the performance. We found that the probability of the <|nospeech|> token alone is not sufficient to distinguish a segment with no speech, but combining the no-speech probability threshold of 0.6 and the average log-probability threshold of −1 makes the voice activity detection of Whisper more reliable." (Section 4.5 in arXiv v1; Appendix A.1 in ICML/PMLR)

> "Table 7. Long-form transcription performance improves incrementally as additional decoding heuristics are employed. Details on each intervention are described in Section 4.5." (arXiv v1; rows: Greedy decoding only, + Beam search, + Temperature fallback, + Voice activity detection, + Previous text conditioning, + Initial timestamp constraint)

**Discrepancies.**
- **Section and table numbers depend on the version.** "Section 4.5 and Table 7" is correct only for arXiv:2212.04356 v1. In the ICML 2023 PMLR version the same text is **Appendix A.1** ("Strategies for Reliable Long-form Transcription") and the table is **Table 5**; Table 7 in the PMLR version is a different table ("English transcription WER (%) with beam search and temperature fallback"). If the reference list cites ICML 2023, change the pointers to Appendix A.1 / Table 5, or cite the arXiv version for these pointers.
- The thresholds (2.4, −1, 0.6) are in the text, not in Table 7 itself; Table 7 only lists the heuristics and their WERs.
- The paper says "gzip compression rate", not "compression ratio" (the code calls it compression ratio). Also, the no-speech rule combines two conditions (no-speech probability > 0.6 **and** average log-probability < −1), not the no-speech probability alone.

---

## 7. Panayotov et al. 2015, LibriSpeech, and its licence

**Citation.** Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur. Librispeech: An ASR corpus based on public domain audio books. In *2015 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pp. 5206–5210, 2015. doi:10.1109/ICASSP.2015.7178964.

**Canonical URL.** https://doi.org/10.1109/ICASSP.2015.7178964 ; dataset: https://www.openslr.org/12/

**Read.** Citation details via Crossref; the OpenSLR resource page read in full. Paper text not read (no content claim requested).

**Status.** **Verified.** Crossref title: "Librispeech: An ASR corpus based on public domain audio books" (capital A in "An"). OpenSLR page:

> "Identifier: SLR12" / "Summary: Large-scale (1000 hours) corpus of read English speech" / "License: CC BY 4.0" (openslr.org/12)

> "LibriSpeech is a corpus of approximately 1000 hours of 16kHz read English speech, prepared by Vassil Panayotov with the assistance of Daniel Povey." (openslr.org/12, "About this resource")

---

## 8. Niu et al. 2024, RAGTruth, and its licence

**Citation.** Cheng Niu, Yuanhao Wu, Juno Zhu, Siliang Xu, KaShun Shum, Randy Zhong, Juntong Song, Tong Zhang. RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 10862–10878, Bangkok, Thailand, 2024. doi:10.18653/v1/2024.acl-long.585. arXiv:2401.00396.

**Canonical URL.** https://aclanthology.org/2024.acl-long.585/ (DOI resolves via Crossref; arXiv: https://arxiv.org/abs/2401.00396). Code and data: https://github.com/ParticleMedia/RAGTruth

**Read.** Paper: title block, abstract and data-source passages (in part). GitHub: the `LICENSE` file read in full; `README.md` read in full. Repository metadata from the GitHub API (default branch `main`, SPDX licence `MIT`).

**Licence, first line of the LICENSE file (verbatim).**

> `MIT License`

(Line 3: "Copyright (c) 2023 Particle Media". The rest is the standard MIT text.)

**Status.** **Verified with discrepancy.**

**Discrepancies.**
- The repository README's BibTeX lists a different author order and year: `author={Yuanhao Wu and Juno Zhu and Siliang Xu and Kashun Shum and Cheng Niu and ...}`, `year={2023}`, `@misc`. The paper, arXiv record and ACL Anthology all list **Cheng Niu first** and the ACL version is 2024. Use the ACL Anthology entry above.
- The MIT licence covers the repository. The README states no separate data licence. The source passages come from MS MARCO, CNN/Daily Mail and the Yelp Open Dataset (paper, Section 3.2 "Response Generation"), which have their own terms (not checked here); the NeurIPS checklist (item 12) asks you to state both the original and derived licences for re-packaged data.

---

## 9. Li et al. 2023, HaluEval, and its licence

**Citation.** Junyi Li, Xiaoxue Cheng, Wayne Xin Zhao, Jian-Yun Nie, Ji-Rong Wen. HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023)*, pp. 6449–6464, Singapore, 2023. doi:10.18653/v1/2023.emnlp-main.397. arXiv:2305.11747.

**Canonical URL.** https://aclanthology.org/2023.emnlp-main.397/ (arXiv: https://arxiv.org/abs/2305.11747). Code and data: https://github.com/RUCAIBox/HaluEval

**Read.** Paper: title block and abstract (in part). GitHub: `LICENSE` read in full, `README.md` read in full, and the first record of `data/qa_data.json` inspected.

**Licence, first line of the LICENSE file (verbatim).**

> `MIT License`

(Line 3: "Copyright (c) 2020 RUCAIBox". README: "HaluEval uses [MIT License](./LICENSE).")

**QA data format. Yes**, each QA item has a knowledge passage, a question, a right answer and a hallucinated answer.

> "[`qa_data.json`](./data/qa_data.json): 10K hallucinated samples for QA based on [HotpotQA](https://hotpotqa.github.io/) as seed data. For each sample dictionary, the fields `knowledge`, `question`, and `right_answer` refer to the knowledge from Wikipedia, question text, and ground-truth answer collected from HotpotQA. The field `hallucinated_answer` is the generated hallucinated answer correspondingly." (README, "Data Release")

The first record of `data/qa_data.json` has exactly these four keys: `knowledge`, `question`, `right_answer`, `hallucinated_answer`.

**Status.** **Verified.**

**Caveat.** Crossref lists the third author as "Xin Zhao"; the paper and arXiv give "Wayne Xin Zhao". Use "Wayne Xin Zhao". The QA items are built from HotpotQA, and the HotpotQA site says "HotpotQA is distributed under a CC BY-SA 4.0 License" (https://hotpotqa.github.io/). That matters for the derived-licence statement in checklist item 12: the share-alike terms may apply to the knowledge passages even though the repository code is MIT.

---

## 10. Cohen-Wang et al. 2024, ContextCite

**Citation.** Benjamin Cohen-Wang, Harshay Shah, Kristian Georgiev, Aleksander Mądry. ContextCite: Attributing Model Generation to Context. In *Advances in Neural Information Processing Systems 37 (NeurIPS 2024)*, pp. 95764–95807, 2024. doi:10.52202/079017-3035. arXiv:2409.00729.

**Canonical URL.** https://proceedings.neurips.cc/paper_files/paper/2024/hash/adbea136219b64db96a9941e4249a857-Abstract-Conference.html (arXiv: https://arxiv.org/abs/2409.00729)

**Read.** In part: Section 2 (2.1–2.3) and footnote 4, arXiv v2.

**Claim.** Sources are removed by removing their tokens from the context (Section 2.2). **Supported.**

> "To formalize these metrics, we first define a context ablation as a modification of the context that excludes certain sources. To exclude sources, we choose to simply remove the corresponding tokens from the context⁴." (Section 2.2)

> "⁴ This is a design choice; we could also, for example, replace excluded sources with a placeholder." (footnote 4)

Sources are defined in Section 2.1: "Each source is just a subset of the tokens in the context".

**Status.** **Verified.** The DOI 10.52202/079017-3035 resolves (Crossref: "Advances in Neural Information Processing Systems 37", pages 95764–95807, same four authors).

---

## 11. Li, Monroe, Jurafsky 2016, Representation Erasure

**Citation.** Jiwei Li, Will Monroe, Dan Jurafsky. Understanding Neural Networks through Representation Erasure. arXiv preprint arXiv:1612.08220, 2016.

**Canonical URL.** https://arxiv.org/abs/1612.08220

**Read.** Title block and abstract (citation check only).

**Status.** **Verified.** arXiv record: submitted 24 Dec 2016, v3 10 Jan 2017, cs.CL; authors as cited (Stanford). No peer-reviewed venue was found, so cite as an arXiv preprint (year 2016).

---

## 12. Petsiuk, Das, Saenko 2018, RISE

**Citation.** Vitali Petsiuk, Abir Das, Kate Saenko. RISE: Randomized Input Sampling for Explanation of Black-box Models. In *Proceedings of the British Machine Vision Conference (BMVC)*, 2018. arXiv:1806.07421.

**Canonical URL.** http://bmvc2018.org/contents/papers/1064.pdf (official BMVC PDF, 13 pages, confirmed to load; arXiv: https://arxiv.org/abs/1806.07421)

**Read.** In part: Section 1 (Introduction) and Section 4.1 (Evaluation Metrics) in both the BMVC PDF and arXiv v3; Appendix A (Algorithms 1 and 2) in arXiv v3.

**Claim.** RISE defines the deletion and insertion metrics (area under the curve when removing / inserting the most important pixels first). **Supported.**

> "Motivated by [8], we propose two automatic evaluation metrics: deletion and insertion. The deletion metric measures the drop in the probability of a class as important pixels (given by the saliency map) are gradually removed from the image. A sharp drop, and thus a small area under the probability curve, are indicative of a good explanation." (Section 1)

> "The insertion metric, on the other hand, captures the importance of the pixels in terms of their ability to synthesize an image and is measured by the rise in the probability of the class of interest as pixels are added according to the generated importance map." (Section 1)

> "Specifically, this metric measures a decrease in the probability of the predicted class as more and more important pixels are removed, where the importance is obtained from the importance map. A sharp drop and thus a low area under the probability curve (as a function of the fraction of removed pixels) means a good explanation. The insertion metric, on the other hand, takes a complementary approach. It measures the increase in probability as more and more pixels are introduced, with higher AUC indicative of a better explanation." (Section 4.1, "Causal metrics for explanations")

> "As a result, we set the image regions to constant values when removing them for the deletion metric evaluation." and, for insertion, pixels are "introduced to an initially blurred canvas" (Section 4.1)

**Discrepancies.**
- "Motivated by [8]": the authors present the metrics as their proposal but motivated by earlier work, so "defines" is fair, "first introduced" would overstate it.
- The algorithms (Algorithm 1 DELETION, Algorithm 2 INSERTION, "According to S, set next N pixels in I to 0", "d ← AreaUnderCurve(h_i vs. i/n, ∀i = 0, . . . n)") appear only in the arXiv version's Appendix A, not in the 13-page BMVC PDF. Cite arXiv if you point to the algorithms.

---

## 13. Qwen3 and Phi-4-mini: reports, licences, gated flags

**Citation (Qwen3).** Qwen Team (An Yang, Anfeng Li, Baosong Yang, et al.). Qwen3 Technical Report. arXiv preprint arXiv:2505.09388, 2025.
**Canonical URL.** https://arxiv.org/abs/2505.09388 ; model: https://huggingface.co/Qwen/Qwen3-4B

**Citation (Phi-4-mini).** Microsoft (Abdelrahman Abouelenin, Atabak Ashfaq, Adam Atkinson, et al.). Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs. arXiv preprint arXiv:2503.01743, 2025.
**Canonical URL.** https://arxiv.org/abs/2503.01743 ; model: https://huggingface.co/microsoft/Phi-4-mini-instruct

**Read.** Title blocks and abstracts of both reports; the Hugging Face model API records; each model card's front matter and the first lines of each repo's `LICENSE` file.

**Hugging Face API (queried 2026-12-25, no token sent).**

| Model | `gated` | `private` | Card `license` | LICENSE file opens with | Commit `sha` | `lastModified` |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3-4B | `false` | `false` | `apache-2.0` | "Apache License / Version 2.0, January 2004" | 1cfa9a7208912126459214e8b04321603b3df60c | 2025-07-26 |
| microsoft/Phi-4-mini-instruct | `false` | `false` | `mit` | "Microsoft. / Copyright (c) Microsoft Corporation. / MIT License" | cfbefacb99257ffa30c83adab238a50856ac3083 | 2025-12-10 |

Neither repo is gated.

Qwen3 report:

> "To facilitate reproducibility and community-driven research and development, all Qwen3 models are publicly accessible under Apache 2.0." (Abstract)

> "The Qwen3 series includes 6 dense models, namely Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, Qwen3-8B, ..." (Section 2)

Phi-4-mini report:

> "Phi-4-Mini is a 3.8-billion-parameter language model trained on high-quality web and synthetic data" (Abstract)

**Status.** **Verified with discrepancy.**

**Discrepancies.**
- The full arXiv title of the Phi report is "Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs", not just "Phi-4-Mini Technical Report".
- The Qwen3-4B card cites the report as `author={Qwen Team}`; the arXiv record lists 60 named authors starting with An Yang. Either form is acceptable; be consistent.
- The model weights change over time. Record the commit sha above (or the one you actually downloaded) in the paper for reproducibility.

---

## 14. NeurIPS paper checklist (most recent edition) and NeurIPS 2027

**Edition found.** **NeurIPS 2026.** The checklist ships in the 2026 LaTeX style archive as `checklist.tex` (16 items), and the guidelines page is unversioned.
- Style archive (verbatim source used): https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip (linked from https://neurips.cc/Conferences/2026/CallForPapers)
- Guidelines page: https://neurips.cc/public/guides/PaperChecklist

**Read.** **Read in full** (`checklist.tex` and the guidelines web page). The full verbatim list of 16 items with guidelines is saved at `paper/refs/neurips-2026-checklist.md`.

The 16 items: 1 Claims; 2 Limitations; 3 Theory assumptions and proofs; 4 Experimental result reproducibility; 5 Open access to data and code; 6 Experimental setting/details; 7 Experiment statistical significance; 8 Experiments compute resources; 9 Code of ethics; 10 Broader impacts; 11 Safeguards; 12 Licenses for existing assets; 13 New assets; 14 Crowdsourcing and research with human subjects; 15 Institutional review board (IRB) approvals or equivalent for research with human subjects; 16 Declaration of LLM usage.

**Discrepancy.** The web guidelines page keeps older wording for some items (for example item 4) and does not number items 1–2. The LaTeX file is what goes in the PDF ("Do not modify the questions"), so it is the authoritative text.

**NeurIPS 2027.** **No call for papers exists yet.** https://neurips.cc/Conferences/2027/CallForPapers and https://neurips.cc/Conferences/2027 both return HTTP 404. The Future Meetings page lists only "2027 -- Europe" and "2028 -- Western United States" (https://neurips.cc/Conferences/FutureMeetings). A web search found no official 2027 call; a NeurIPS blog post says the 2027 fee arrangements will be announced before the 2027 call for papers.

---

## 15. NeurIPS 2025 LLM policy for authors

**Source.** NeurIPS 2025 LLM Policy. https://neurips.cc/Conferences/2025/LLM

**Read.** **Read in full** (the authors' and reviewers' sections and the FAQ).

**Claim.** Authors are responsible for content and references produced with LLMs. **Supported.**

> "Second, authors are responsible for the entire content of the paper, including all text, figures, and references. Therefore, while authors are welcome to use any tool they wish for preparing and writing the paper, they must ensure that all content is correct and original." (NeurIPS 2025 LLM Policy for Authors)

Related sentences on the same page:

> "Examples of such violations include content that is not scientifically sound (e.g. using references generated by an LLM without conducting the due diligence to verify correctness, existence and appropriateness in the manuscript's context).." (NeurIPS 2025 LLM Policy for Authors; the double full stop is in the original)

> "You, as an author, are fully responsible for all the content in your paper, including text, figures, and methodology, regardless of what tools (e.g., LLMs) you have used. You must ensure that: All content is correct (e.g., no citations of non-existent material) and original (e.g., no plagiarism or self-plagiarism)" (FAQ 2)

**Note.** The 2026 checklist item 16 points to "our LLM policy in the NeurIPS handbook". If you submit to the 2026 cycle or later, check the 2026 Main Track Handbook (https://neurips.cc/Conferences/2026/MainTrackHandbook) for the current wording; it was not read here.

---

## Summary

| # | Reference | Status | Note |
| --- | --- | --- | --- |
| 1 | Koenecke et al. 2024, Careless Whisper | Verified | Association only; API-based, sentence-level audio |
| 2 | Adebayo et al. 2018, Sanity Checks | Verified (read in full) | No numeric pass threshold; Guided Backprop wording differs between NeurIPS and arXiv v3 |
| 3 | Grabisch & Roubens 1999 | Verified with discrepancy | Primary text not read (paywall, Springer 503); formula confirmed from the same authors' 2000 paper; pairwise index originates with Murofushi & Soneda 1993 |
| 4 | Shapley 1953 | Verified (read in full as RAND P-295) | Formula is Eq. (13); superadditivity used only in Corollary 1; pages 307–317 (Crossref says 307–318) |
| 5 | Holm 1979 | Verified (citation details only) | No DOI; JSTOR 4615733; no open copy reachable on 2026-12-26 (a third-party copy returned 403) |
| 6 | Radford et al. 2023, Whisper | Verified with discrepancy | Section 4.5/Table 7 is arXiv v1 numbering; ICML version uses Appendix A.1/Table 5 |
| 7 | Panayotov et al. 2015 + licence | Verified | CC BY 4.0 on openslr.org/12 |
| 8 | Niu et al. 2024, RAGTruth + licence | Verified with discrepancy | LICENSE: MIT; README BibTeX has the wrong author order and year |
| 9 | Li et al. 2023, HaluEval + licence | Verified | LICENSE: MIT; QA format confirmed |
| 10 | Cohen-Wang et al. 2024, ContextCite | Verified | Section 2.2 plus footnote 4 |
| 11 | Li, Monroe, Jurafsky 2016 | Verified | arXiv preprint only |
| 12 | Petsiuk et al. 2018, RISE | Verified | Algorithms only in the arXiv appendix |
| 13 | Qwen3 / Phi-4-mini | Verified with discrepancy | Both `gated: false`; Apache-2.0 and MIT; Phi report has a longer full title |
| 14 | NeurIPS checklist | Found: NeurIPS 2026 | No NeurIPS 2027 call yet |
| 15 | NeurIPS 2025 LLM policy | Verified | Sentence quoted |
| 16 | Murofushi & Soneda 1993 | Not read | Japanese symposium paper; cited second-hand from entry 17 |
| 17 | Grabisch, Marichal & Roubens 2000 | Verified (read in part) | Source of the interaction index as the draft states it |

## DOIs for automated checking

- 10.1145/3630106.3658996
- 10.1007/s001820050125
- 10.1515/9781400881970-018
- 10.1109/ICASSP.2015.7178964
- 10.18653/v1/2024.acl-long.585
- 10.18653/v1/2023.emnlp-main.397
- 10.52202/079017-3035

All seven resolve in Crossref with matching titles and authors (checked with the research-hound `verify_citations.py` script and direct Crossref queries; the script's "failed" entries were the same DOIs picked up with a trailing full stop or comma from the prose). Report: `paper/refs/references_citation_report.json`.

## 16. Murofushi and Soneda 1993, the pairwise interaction index

**Citation.** T. Murofushi, S. Soneda. Techniques for reading fuzzy measures (III): interaction index. *9th Fuzzy System Symposium*, pp. 693–696, Sapporo, Japan, May 1993. In Japanese.

**Read.** **Not read.** A symposium paper in Japanese with no copy found. The entry is copied from reference [15] of Grabisch, Marichal and Roubens, *Mathematics of Operations Research* 25(2), 2000 (author copy linked in section 3), read on 2026-12-25, which also states: "The origin of the idea is due to Murofushi and Soneda [15], who proposed an interaction index among a pair of criteria, based on multiattribute utility theory."

**Status.** **Cited second-hand.** Cited only for the origin of the pairwise index, together with Grabisch and Roubens 1999 for its axiomatisation.

---

## 17. Grabisch, Marichal and Roubens 2000, the source of the interaction index as the draft states it

**Citation.** Michel Grabisch, Jean-Luc Marichal, Marc Roubens. Equivalent representations of set functions. *Mathematics of Operations Research* 25(2):157–178, 2000.

**Read.** In part: Section 1 (the definitions of the Shapley and Banzhaf interaction indices and their history) and the reference list, from the author copy linked in section 3, read on 2026-12-25.

**Claims it supports.** The pairwise Shapley interaction index of the draft (Section 1, Eq. (5) with S = {i, j}; derivation in section 3 above). "The origin of the idea is due to Murofushi and Soneda [15], who proposed an interaction index among a pair of criteria" and "the interaction indices I_B and I_Sh were axiomatically characterized by Grabisch and Roubens [9]" (Section 1). The draft cites it as [13] for the definition and names [8] and [3] as the origin and the axiomatisation it reports.
