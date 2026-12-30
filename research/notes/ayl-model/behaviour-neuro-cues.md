# What changes in a person's speech when they lie: behavioural, psychological and neuroscientific evidence (additions to the existing notes)

Search date: 2026-12-30. This note builds on three existing notes and does not repeat them: `research/notes/ayl-behaviour.md` (DePaulo 2003 vocal and timing table, moderators, Luke 2019, cognitive-load interviewing, CIT physiology, Foucher and Huckauf 2026), `ayl-neuro.md` (fMRI and EEG meta-analyses, speech production models, arousal and F0, the microtremor claim) and `verified-citations.md`. Where a number is already verified there, it is only named here, not re-derived.

Tags used on every claim:
- **VERIFIED (what was read)**: I read the number in the primary source (full text, a table, or the abstract) today.
- **UNVERIFIED (why)**: search summary, secondary source, paywalled, or OCR too poor to trust.
- "My arithmetic" and "Inference" mark my own steps.

PDFs were downloaded to a scratch folder and converted with pdftotext. Some scanned PDFs had poor OCR; that is flagged where it matters.

---

## 1. What do the meta-analyses report for each vocal and verbal speech cue?

### Takeaway
No meta-analysis since 2015 has pooled vocal or paraverbal cues. I found none from 2020 to 2026 in three searches. The vocal picture therefore still rests on DePaulo et al. 2003 and Sporer and Schwandt 2006: small effects for pitch (about d = 0.2) and response latency (about d = 0.2, but 0.02 in DePaulo), and roughly zero for pauses, filled pauses, speech errors and rate. Verbal content cues measured by software (Hauch et al. 2015) are also small, |g| of 0.1 to 0.3. The largest single effect is fewer words in lies (g = 0.24), and it is strongly moderated. The one large recent effect concerns human judgement of detail richness (d of about 0.9 to 1.9, Verschuere et al. 2023), which is a content judgement, not a vocal measure.

### Cited Findings

**Nonverbal and "nervousness" rows of DePaulo et al. 2003 (missing from the earlier notes)**. d = lies minus truths; N = participants, k = estimates.
- Eye contact d = 0.01 (95% CI -0.06 to 0.08), N = 1,491, k = 32. Gaze aversion d = 0.03 (-0.11 to 0.16), N = 411, k = 6. Blinking d = 0.07 (-0.01 to 0.14), k = 17. Self-fidgeting d = -0.01 (-0.09 to 0.08), k = 18. Undifferentiated fidgeting d = 0.16* (0.03 to 0.28), k = 14. "Nervous, tense (overall)" d = 0.27* (0.16 to 0.38), N = 571, k = 16. **VERIFIED (cue tables in the PDF, rows 027, 028, 061, 066, 068, 070)**, [DePaulo et al. 2003](https://smg.media.mit.edu/library/DePauloEtAl.Cues%20to%20Deception.pdf)
- Vocal and timing rows (latency 0.02, rate 0.07, silent pauses 0.01, filled pauses 0.00, errors 0.00, pitch 0.21, vocal tension 0.26, uncertainty 0.30) are already VERIFIED in `ayl-behaviour.md` section 2.1 and `verified-citations.md`.

**Sporer and Schwandt 2006, paraverbal cues (primary still paywalled)**
- Number of words d = -0.018, k = 8. Message duration d = -0.078, k = 23. **UNVERIFIED at the primary: secondary, quoted in Hauch's 2015 dissertation (read)**, whose author is a co-author of Sporer, [Hauch 2015 dissertation, p. 57 to 58](https://jlupub.ub.uni-giessen.de/bitstreams/6782d628-1336-40ee-815a-904f7fd6c65e/download)
- Pitch r = 0.101 (p = .044) and response latency r = 0.106 (p = .001). **UNVERIFIED (search-engine extract of the abstract on ResearchGate; the page was not opened)**, [ResearchGate record](https://www.researchgate.net/publication/229806802_Paraverbal_indicators_of_deception_A_meta-analytic_synthesis). My arithmetic: d = 2r / sqrt(1 - r^2) gives d ≈ 0.20 for pitch and ≈ 0.21 for latency. That fits Levine's 2018 secondary values of 0.18 and 0.21 (in `ayl-behaviour.md` 2.3), and suggests the primary reports r, not d.
- Hauch reports that in Sporer and Schwandt, motivation made paraverbal cues (pitch, latency) stronger, while it made verbal cues weaker (see section 2). **UNVERIFIED (secondary, Hauch dissertation p. 70)**, [Hauch 2015](https://jlupub.ub.uni-giessen.de/bitstreams/6782d628-1336-40ee-815a-904f7fd6c65e/download)

**Hauch, Blandón-Gitlin, Masip and Sporer 2015: linguistic cues counted by software (PSPR 19(4), 307 to 342)**
- Scope: 44 studies, operational definitions for 79 cues, 50 cues analysed under six research questions. Effect sizes are Hedges' g_u. **Sign is reversed from DePaulo: positive means more in true accounts.** **VERIFIED (dissertation chapter that is the manuscript of the PSPR article: abstract, results text and Table 1; the published PSPR version was not read, so small numeric differences are possible)**, [Hauch 2015 dissertation, Table 1, pp. 112 to 116](https://jlupub.ub.uni-giessen.de/bitstreams/6782d628-1336-40ee-815a-904f7fd6c65e/download); [PSPR DOI](https://doi.org/10.1177/1088868314556539)
- Results (g_u [95% CI], k, N accounts), all from the same Table 1:
  - Word quantity 0.24 [0.19, 0.29], k = 42, N = 6,713, I² = 87%: liars use fewer words.
  - Sentence quantity -0.33 [-0.44, -0.21], k = 9: liars use *more* sentences, against the prediction.
  - Content word diversity 0.48 [0.34, 0.61], k = 7 to 9. Type-token ratio 0.14 [0.07, 0.21], k = 22. Exclusive words ("but", "except") 0.24 [0.17, 0.31].
  - Tentative words 0.13 [0.06, 0.20]: truth tellers used *more* tentative words, against the prediction. Certainty -0.06 [-0.14, 0.01], not significant. Modal verbs 0.00.
  - Negations -0.15 [-0.22, -0.09]. Negative emotion words only -0.18 [-0.24, -0.12], k = 24. Anger words -0.27 [-0.35, -0.19]. Anxiety and sadness words not significant.
  - First-person singular -0.06 [-0.13, 0.00], not significant. Total first-person 0.14 [0.06, 0.22]. Second-person -0.10. Third-person -0.10.
  - Sensory-perceptual processes 0.05 [-0.01, 0.12], not significant. Hearing words 0.17 [0.09, 0.25]. Time and space words not significant.
  - Cognitive-process words 0.09 [0.01, 0.16]. Insight words 0.13 [0.05, 0.21].
  - Writing errors -0.01, not significant.
- Moderators (dissertation pp. 69 to 70, **VERIFIED, results text**): the word-count effect was 0.54 for negative events only, and 0.69 in face-to-face interaction; for computer-mediated communication it reversed (-0.41). Unmotivated liars cut words most (0.47) against 0.19 (moderate) and 0.18 (high motivation).
- The authors compare this with DePaulo et al.: DePaulo's "uncertainty" (d = 0.30) is a rater impression, while software word counts of tentative and certain words do not reproduce it (dissertation p. 58). **VERIFIED (results text)**.

**Cognitive approach meta-analyses (Vrij, Fisher and Blank 2017; Mac Giolla and Luke 2021)**
- Vrij et al. 2017: 71% vs 56% overall accuracy over 14 direct comparisons. **VERIFIED earlier (abstract via Crossref, `ayl-behaviour.md` section 3)**. The split of 67% truth and 67% lie accuracy against 57% and 47% is **UNVERIFIED (search summary of a repository record)**, [KrimDok record](https://krimdok.uni-tuebingen.de/Record/1846275679); [DOI](https://doi.org/10.1111/lcrp.12088)
- Mac Giolla and Luke 2021: 60.00% [56.42, 63.53], bias-corrected 55.03% [48.83, 61.16]. Naive observers 52.37%, observers told which cues to use 75.81%. **VERIFIED earlier (abstract, `ayl-behaviour.md`)**. "Almost 16,000 veracity judgments" is **UNVERIFIED (Psychology Today blog)**, [DOI](https://doi.org/10.1002/acp.3777)
- Neither full text was reachable, so the speech-specific cue effects inside these meta-analyses (rate, hesitations under load) remain unextracted.

**Large preregistered study since 2020: Verschuere et al. 2023, Nature Human Behaviour 7(5), 718 to 728**
- Nine studies covering handwritten statements, transcripts, videotaped and live interviews. Unguided judgements were at chance, for example Study 1 d = 0.10 (95% CI -0.35 to 0.55). Judging only "detailedness" gave d = 0.89 (0.36 to 1.41) in Study 1 and d = 1.11 in the preregistered Studies 2 and 3. Studies 4, 6 and 7 gave d = 0.75, 1.86 and 1.73. In Studies 2 and 3, AUC was 0.61 and 0.53 unguided, against 0.72 and 0.75 for the single cue "verifiability". Accuracy was 50 to 52% unguided against 65 to 70% with one cue. Studies 8 and 9: one cue 58.93% and 66.41%, multiple cues 54.26% and 59.14%. In Study 7 a gaze-aversion-only rule gave d = 0.21. **VERIFIED (published version via UvA repository: summary table, Study 1 to 3 results, Table 2)**, [Verschuere et al. 2023](https://pure.uva.nl/ws/files/259821320/s41562-023-01556-2.pdf)

**Recent primary studies of speech timing (no meta-analysis)**
- Gullberg, Johansson and Johansson (Language and Cognition 2026, 18, e3). 31 Swedish speakers, within-subject, 124 narratives about short films (two true, two with an altered detail), recorded over Zoom on laptop microphones. Pauses were silences of 200 ms or more, with filled pauses coded separately. In speech, "deception decreased the total number of pauses, but in longer deceptive texts, pausing instead increased". **VERIFIED (abstract and method section)**, [Gullberg et al. 2026](https://doi.org/10.1017/langcog.2025.10051)
- A 2025 Finnish study of deceptive picture descriptions (Speech Communication) reportedly "did not find a consistent increase in pitch and response latency". **UNVERIFIED (search snippet; the publisher returned 403)**, [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0167639325001141)
- A secondary claim that Vrij and Fisher (2025) found only 28% of 50 cues significant is **UNVERIFIED (secondary web page; primary not identified)**.

**Data resource found (text, not audio)**
- The Deception Archive: 41 public verbal deception datasets, 387,995 truthful or deceptive statements, standardised, built on a systematic review. **VERIFIED (arXiv abstract)**, [Borgese et al., arXiv 2611.12196](https://arxiv.org/pdf/2611.12196)

### Inferences
- Pooled vocal and timing effects (|d| ≤ 0.3) would give at most a single-cue AUC of about 0.56 to 0.58 (Phi(d/√2), arithmetic as in `ayl-behaviour.md`). A voice model trained on generic lie and truth labels has very little real signal to learn unless the protocol enlarges it.
- The strongest text-level cues (fewer words, lower lexical diversity, fewer exclusive words) are things an ASR transcript plus an LLM can count. Hauch shows they shrink under motivation and reverse in computer-mediated settings. Words-only baselines should therefore be stratified by motivation and medium.
- "Detail richness" is the best available single cue (Verschuere 2023). It is a content property, so in a voice-versus-words-versus-both comparison it belongs to the words arm.
- Sign conventions differ between meta-analyses (DePaulo: positive means more in lies; Sporer, and Hauch: positive means more in truths). A pre-registration should state the convention for every cue.

### Gaps
- Sporer and Schwandt 2006 per-cue d, k and CI at the primary: paywalled, and no repository copy was found. Its full set of nine cues with confidence intervals is still unverified.
- The PSPR-published Hauch numbers were not compared with the dissertation version.
- The cue-level results (speech rate, hesitations) inside Vrij et al. 2017 and Mac Giolla and Luke 2021 were not extracted: full texts not reached.
- No 2020 to 2026 meta-analysis or multi-lab preregistered replication of vocal or paraverbal cues was found. Absence in searches is not proof of absence; PsyArXiv and OSF were not searched directly.

---

## 2. Which cues hold up when stakes are high or motivation is real, and which disappear?

### Takeaway
Real motivation pushes cue types in opposite directions. Paraverbal cues get slightly larger: pitch rises (d = 0.59 when motivated, from DePaulo), and motivated lies are a little easier to detect (Bond and DePaulo 2006, d = 0.17). Verbal-content cues get smaller: liars control their word count. The few true high-stakes datasets point to longer pauses and fewer blinks (police suspects, n = 16) and fewer, more tentative words (televised pleas, n = 78). Speech rate and hesitations did not differ in the pleas. Nothing acoustic beyond pauses has been measured in real high-stakes speech in the sources I could read.

### Cited Findings
- Motivated vs unmotivated senders, within studies: lie-truth discrimination is better for motivated senders, weighted mean d = 0.171 (± 0.047), 42 comparisons (the "motivational impairment" effect). **VERIFIED (Table 3, scanned copy read in part)**, [Bond and DePaulo 2006](https://doi.org/10.1207/s15327957pspr1003_2)
- Prepared vs unprepared lies, within studies: unprepared lies are easier to detect, d = -0.144 (± 0.063), 24 comparisons. **VERIFIED (Table 4)**, [Bond and DePaulo 2006](https://doi.org/10.1207/s15327957pspr1003_2)
- DePaulo moderators: pitch 0.59 motivated vs -0.02 unmotivated; motivated liars slightly *more* fluent (filled pauses -0.13, non-ah disturbances -0.10); transgression lies longer latency 0.27 and more tension 0.51. Already **VERIFIED in `ayl-behaviour.md` 2.2**.
- Software-counted verbal cues weaken with motivation: word-count effect 0.47 unmotivated, 0.19 moderate, 0.18 high. Temporal details differed only without motivation. But negative-emotion words rose most in highly motivated liars (-0.56 and -1.03). **VERIFIED (Hauch dissertation, moderator text p. 70)**, [Hauch 2015](https://jlupub.ub.uni-giessen.de/bitstreams/6782d628-1336-40ee-815a-904f7fd6c65e/download)
- RT tasks: motivation to beat the test lowers the RT deception effect (1.110 vs 1.386). Suchotzki et al. note this runs against the motivational impairment found for verbal and nonverbal cues. **VERIFIED (accepted manuscript, discussion)**, [Suchotzki et al. 2017](https://biblio.ugent.be/publication/8512398/file/8512399.pdf)
- Real police interviews, 16 suspects (murder, rape, arson). Truth and lie clips were set by witness statements and forensic evidence, and compared within suspect. "The suspects blinked less frequently and made longer pauses during deceptive clips than during truthful clips. Eye contact was maintained equally ... large individual differences were present." **VERIFIED (abstract via Europe PMC)**, [Mann, Vrij and Bull 2002](https://doi.org/10.1023/a:1015332606792). Vrij adds that male suspects reduced hand and arm movements, and reads the blink decrease as cognitive load, not nervousness. **VERIFIED (Vrij 2004 review, pp. 6 to 7, read)**, [Vrij 2004](https://pure.port.ac.uk/ws/portalfiles/portal/207225/Vrij_2004.pdf)
- Televised pleas for a missing relative. N = 78 (35 later convicted of killing the relative), coded frame by frame.
  - Complete plea: the MANOVA on speech rate, word count and hesitations was not significant, F(3, 73) = 2.10, partial η² = .08. Tentative words were higher in liars, 8.44% vs 4.84%, F(1, 76) = 8.30, η² = .10. Pronouns and emotion words did not differ.
  - Direct-appeal segment (n = 52): liars used fewer words, 22.47 vs 45.44 in the text (Table 3 gives 47.77 for genuine pleaders, an internal inconsistency), F(1, 50) = 9.50, η² = .16. Tentative words were 13.94% vs 5.45% in the text, F(1, 50) = 15.40, η² = .24. Speech rate was 141.50 vs 147.68 words per minute and hesitations 1.07% vs 1.34% (Table 3), with no significant follow-up reported.
  - **VERIFIED (abstract, results, Table 3, read in part)**, [ten Brinke and Porter 2012](https://humintell.com/wp-content/uploads/2022/04/Crymeariver20121.pdf)
- A later follow-up by ten Brinke on new plea cases reportedly found "mixed evidence" that the 2012 cues held. **UNVERIFIED (search summary; paper not identified or read)**.
- Wright Whelan, Wagstaff and Wheatcroft (2014), same paradigm: more equivocal language and speech errors in deceptive appeals, 78% classification. **UNVERIFIED (search summary)**, [accepted version PDF, not read](https://eprints.glos.ac.uk/6632/9/Highstakes%20lies_verbal-non-verbalcues_to%20deception_PPL_accepted%20version.pdf)

### Inferences
- The cue most consistent across low-stakes lab work (DePaulo planning moderator), real suspects (Mann 2002) and the 2026 spoken CIT (Foucher and Huckauf) is a timing cue: pausing and latency when the lie is unplanned. It is also the cue that reverses for planned lies and in free-choice games (Loy et al. 2018, in `ayl-behaviour.md`). It is conditional, not universal.
- Both high-stakes datasets are small, between-person in practice (pleas) or few-person (16 suspects), and from video. Neither measured F0, intensity or voice quality. Court-clip datasets (the "0.573 and 0.643" benchmarks in the project plan) are in the same position, so a high-stakes voice result there would be a first, and needs strong confound controls.

### Gaps
- No real-stakes study with acoustic measures (F0, jitter, intensity) of verified lies vs truths was found. The Kirchhübel thesis and NIJ field work (in the earlier notes) remain the closest.
- Mann et al. 2002 effect sizes (pause length in seconds, d) were not read: the full text was not reached.

---

## 3. What does the spoken CIT and reaction-time deception literature show?

### Takeaway
Key-press RT lie effects are large (d of about 1.0) but can be removed. Countermeasures reduce them to d = 0.13, not significant. 360 practice trials erased a 109 ms lie cost to 16 ms. Prefrontal brain stimulation shifts lie latency in verbal answers too. Spoken-response CIT work is still limited to Foucher and Huckauf 2026 and Walczyk's open-question RT studies. I found no CIT that analysed the acoustics of the spoken answers, and no meta-analysis of voice-onset latency in deception.

### Cited Findings
- Countermeasure meta-analysis: 17 independent studies (9 aIAT, 5 CIT, 3 Sheffield Lie Test), 384 participants in the body text (the abstract says 348). Pooled d = 0.128, 95% CI [-0.172, 0.429]. Egger test not significant. Q(16) = 104.162, I² ≈ 85%. The authors note that 9 of the 17 used the aIAT, which may be easier to fake. **VERIFIED (accepted manuscript, "Countermeasure meta-analysis" results and discussion)**, [Suchotzki et al. 2017](https://biblio.ugent.be/publication/8512398/file/8512399.pdf). This closes the open item in `verified-citations.md`.
- Training removes the RT cost (differentiation-of-deception task, key presses, 48 participants, 16 per group):
  - Baseline: lies 596.48 ms vs truths 520.79 ms, F(1, 45) = 116.19, η²p = .72.
  - Instruction to speed up shrank the lie-truth gap from 111.54 to 62.73 ms (d = 0.88), but lies stayed slower (559.65 vs 496.92 ms, d = 1.04).
  - Training (360 practice trials) shrank the gap from 108.67 to 15.82 ms (d = 1.30). After training, lies 521.25 ms vs truths 505.44 ms, t(15) = 1.45, d = 0.23, not significant.
  - **VERIFIED (abstract and results, read)**, [Hu, Chen and Fu 2012](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2012.00488/pdf)
- Walczyk et al. 2003: Experiment 1 (92 adults), constructing a lie "added reliably to response time". Experiment 2 (121 adults), the decision to lie added to response time "in the case of open-ended questions". **VERIFIED (abstract via Crossref)**. Whether answers were spoken and timed by voice key is **UNVERIFIED (not stated in the abstract)**, [Walczyk et al. 2003](https://doi.org/10.1002/acp.914)
- Lie RT in a computer task, 15 adults: 1,153.4 ± 42.0 ms for lies vs 1,039.6 ± 36.6 ms for truths, F(1, 14) = 27.25. **VERIFIED (abstract via Europe PMC)**, [Priori et al. 2008](https://doi.org/10.1093/cercor/bhm088)
- Spoken CIT with a live questioner: reveal 1,112 ms, fake 1,930 ms, conceal 2,134 ms. Already VERIFIED in `ayl-behaviour.md` 4.3 (Foucher and Huckauf 2026).
- Voice keys are less accurate than manual alignment, and onset detection is biased by the first phoneme. **UNVERIFIED (search summary of methods papers; not read)**. This matters because "yes" and "no" begin with different sounds.

### Inferences
- If the model learns "latency before the answer", it is learning a cue that a trained or coached speaker can erase (Hu 2012, Suchotzki countermeasures). A pre-registered test should include a group told about the cue, and should report results with and without it.
- In key-press work the effect needs about 20 or more matched trials per person (`ayl-behaviour.md` 4.2). Court or game-show clips give one or a few answers per person, so they cannot reproduce the paradigm in which the RT effect is large.
- For a cue model trained on synthetic pauses and pitch rises (plan step 1): the real effect sizes to inject should be on the order of the 49 to 115 ms RT differences and an F0 shift of about 0.2 SD, not exaggerated ones. Otherwise the cue model will be tuned to effects far larger than those in real lies (inference).

### Gaps
- No spoken (voice-onset) RT-CIT or Sheffield Lie Test study was found besides Foucher and Huckauf 2026. Japanese police-science CIT work with spoken answers was not searchable.
- The size of the RT effect for *spoken* vs key-press responses in the same people is unknown.

---

## 4. Brain basis, how it would show in timing and voice, individual differences and rehearsed liars

### Takeaway
The imaging meta-analyses (covered in `ayl-neuro.md`) show prefrontal, parietal and insula control networks, with nothing unique to lying. The new evidence here is causal. Stimulating prefrontal cortex changes lie latency, both slower (anodal DLPFC, Priori 2008) and faster (cathodal aPFC, Karim 2010; DLPFC for verbal and motor answers, 2012). That fits the view that lie latency is a control cost the brain can adjust. Lying is very unevenly spread across people: a small group of prolific liars tells most lies, and self-rated good liars rely on verbal strategies (embed the lie in truth, keep it simple). Practice and preparation shrink the timing cost.

### Cited Findings
- Cathodal (inhibiting) tDCS over the anterior prefrontal cortex in 44 adults (mock theft, Guilty Knowledge Test): "faster reaction times in telling lies, but not in telling the truth, a decrease in sympathetic skin-conductance response and feelings of guilt ... and a significantly higher lying quotient". Anodal stimulation had no effect. **VERIFIED (abstract via Europe PMC)**, [Karim et al. 2010](https://doi.org/10.1093/cercor/bhp090)
- Anodal tDCS over dorsolateral PFC (15 adults) increased RT only for one lie type ("lie selected", +16.86 ± 5.0%), not for truths. The authors conclude that "distinctive neural mechanisms underlie different types of lies". **VERIFIED (abstract)**, [Priori et al. 2008](https://doi.org/10.1093/cercor/bhm088)
- Real but not sham DLPFC tDCS reduced response latency for untruthful over truthful answers "across contexts" (guilt-free daily-activity lies, memorised lies, spontaneous lies) and "across modality responses (verbal and motor)". **VERIFIED (abstract; author list not checked)**, [Frontiers in Psychiatry 2012, "Modulation of untruthful responses with non-invasive brain stimulation"](https://doi.org/10.3389/fpsyt.2012.00097)
- No meta-analysis of brain stimulation and deception was found. **UNVERIFIED as absent (one search)**.
- Prevalence: 60% of respondents reported no lies in the past day, and almost half of all lies came from 5% of respondents. **UNVERIFIED (search summary of the abstract; PDF located but not read)**, [Serota, Levine and Boster 2010](https://oakland.edu/Assets/upload/docs/News/2014/Serota-et-al-Prevalence-of-Lying-2010.pdf). In a UK sample of 2,980, 9.7% were estimated to be prolific liars. **UNVERIFIED (search summary)**.
- 194 laypeople: higher self-rated lying ability went with more lies per day and more face-to-face lies. Good liars most often "embed their lies into truthful information", "keep the statement clear and simple" and give plausible details. Poor liars used avoidance. **UNVERIFIED (search summary of the abstract; PMC page not opened)**, [Verigin et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6890208)
- Rehearsal: training erased the RT cost (Hu 2012, section 3, VERIFIED). Prepared lies are harder to detect (Bond and DePaulo 2006, d = -0.144, VERIFIED). Planned lies start sooner than unplanned ones (DePaulo, in `ayl-behaviour.md`). Rehearsed and spontaneous lies use partly different networks (Ganis 2003, abstract only, in `ayl-neuro.md`).
- Individual differences in real suspects: "large individual differences were present". **VERIFIED (abstract)**, [Mann et al. 2002](https://doi.org/10.1023/a:1015332606792)

### Inferences
- The causal chain a voice model could exploit runs: decision to lie and construct the lie → prefrontal control (working memory, inhibition of the true answer) → delayed speech onset and pauses at planning points → perhaps arousal-driven F0 change. Each link is weakened by practice, preparation, stimulation and countermeasures. The latency link is the best supported but also the easiest to train away.
- Because lying is concentrated in a few people and cues vary strongly between people, pooled training data will mix speaker identity with lying. Per-speaker baselines and speaker-held-out testing are essential, not optional.
- Embedding a lie in true information (the good-liar strategy) means most of a deceptive clip is true speech. A clip-level label is a weak label for the few seconds that are false. This argues for the word-level attribution step (plan step 3) to check where the model looks.

### Gaps
- No study links prefrontal stimulation or imaging to *acoustic* features (F0, voice quality) of spoken lies. The link from brain to voice is inference only.
- The Serota and Verigin primaries were not read.

---

## 5. Cues believed but not real, and whether honest people under suspicion show the same changes

### Takeaway
The world's most common belief, gaze aversion (named by 63.66% of 2,320 people in 58 countries), has no real link to lying (d = 0.03). Fidgeting and blinking don't either. Nervousness is real but small (d = 0.27). Speech fillers ("uh") and pauses are believed cues with d of about 0. The critical point for a voice detector: people who are motivated to be believed "look deceptive whether or not they are lying" (Bond and DePaulo 2006). Accusatory interviewing shortens answers, removes the verbal cues and raises false accusations of truth tellers. Any cue driven by arousal will flag honest suspects.

### Cited Findings
- Study 1: 2,320 lifelong residents of 58 countries were asked "How can you tell when people are lying?", giving 11,157 responses coded into 103 beliefs (coder agreement 67.98%, κ = .66). 63.66% mentioned gaze aversion. Next came nervousness (28.15%), incoherent remarks (25.30%) and body movements (25.04%). Facial expression, inconsistency, speech fillers ("uhs"), facial colour and pauses were each mentioned by more than 15%. Gaze aversion was the top belief in 51 of 58 countries. Study 2 used a questionnaire in 63 countries (20 men and 20 women per country). **VERIFIED (journal PDF, Study 1 results and Figure 1)**, [Global Deception Research Team 2006](https://humanities.uct.ac.za/media/254633); [DOI](https://doi.org/10.1177/0022022105282295)
- Against the actual effects: gaze aversion d = 0.03, eye contact 0.01, blinking 0.07, self-fidgeting -0.01 (section 1, VERIFIED). Filled pauses 0.00, silent pauses 0.01 (`ayl-behaviour.md`). Liars are judged to pause and hesitate more (r = .22 to .27 for perceived deception, Hartwig and Bond 2011, in `ayl-behaviour.md`), but they don't.
- 75% of police officers believe liars look away. Officers who endorsed police-manual cues more strongly were worse at telling suspects' truths from lies. **UNVERIFIED for the primaries (secondary: Vrij 2004 review citing Mann et al. and Vrij and Semin 1996; review read)**, [Vrij 2004](https://pure.port.ac.uk/ws/portalfiles/portal/207225/Vrij_2004.pdf)
- Honest people under suspicion:
  - "The accumulated evidence suggests that people who are motivated to be believed look deceptive whether or not they are lying." Between studies, in video-only presentations, motivated senders were judged truthful by 46.84% of receivers vs 54.44% for unmotivated senders. **VERIFIED (discussion and Table 3 text, scanned copy)**, [Bond and DePaulo 2006](https://doi.org/10.1207/s15327957pspr1003_2)
  - 120 mock suspects were interviewed in accusatory, information-gathering or behaviour-analysis style. Accusatory interviews "typically result in suspects making short denials" and "contained the fewest verbal cues to deceit". When 68 police officers judged the tapes, accuracy did not differ by style and was not above chance. Watching accusatory interviews led to more false accusations of truth tellers, and only there were lie judgements tied to higher confidence. Interviewee words: accusatory M ≈ 79 vs information-gathering ≈ 514 and behaviour-analysis ≈ 488. **VERIFIED for the abstract statements; the word counts and test statistics come from poor OCR and should be treated as UNVERIFIED in detail**, [Vrij, Mann, Kristen and Fisher 2007](https://assets.aclu.org/live/uploads/document/foia/2007-Law-Hum-Behav-Cues-to-Deception-and-Ability-to-Detect-Lies-as-a-Function-of-Police-Interview-Styles.pdf)
  - Earlier notes already hold: context changes truth tellers' tempo like liars' (Kirchhübel 2013), reverse-order load makes truth tellers look loaded (Fenn 2015), and polygraph responses "can have other causes" (NRC 2003).
- "Othello error" (Ekman 1985): treating the stress of a truthful person who fears disbelief as a sign of lying. **UNVERIFIED (encyclopedia summary; book not read)**, [Wikipedia summary](https://en.wikipedia.org/wiki/Othello_error)

### Inferences
- A model that learns "nervous voice" (raised F0, tension) would carry the Othello error into software. The design needs an "honest but suspected or high-pressure" condition, for example truth tellers who are accused or offered a reward for being believed, and should report false-positive rates there separately.
- Interview style changes answer length by a factor of about six (OCR-level number). Answer length and word count are among the strongest verbal cues (Hauch). Mixing interview styles across lie and truth clips, or across datasets, can therefore create spurious "lie" signal. Interview style should be a recorded covariate.
- The believed cues (pauses, "uh", gaze) are what LLM annotators and human-written training labels tend to encode. An LLM reading transcripts may reproduce human stereotypes and not valid cues. The words-only arm should be checked against these known null cues (inference).

### Gaps
- No empirical study was found that recorded the *voice acoustics* of honest people under accusation vs neutral questioning.
- Akehurst and Vrij 1999 ("Creating suspects in police interviews") could not be checked: the abstract was not retrieved.
- The ten Brinke follow-up and the Wright Whelan 2014 numbers were not read.
