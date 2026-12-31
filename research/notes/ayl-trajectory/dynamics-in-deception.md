# Signal dynamics and trajectories in deception, concealed-information and cognitive-load research

Search date: 2026-12-30. This note does not repeat `research/notes/ayl-model/behaviour-neuro-cues.md` or the notes it points to (DePaulo 2003 cue table, Suchotzki 2017 RT and countermeasure meta-analysis, Hu 2012 training effect, Foucher and Huckauf 2026 spoken CIT). Those are only named here where they are needed for a comparison.

Tags on every claim:
- **VERIFIED (what was read)**: the number or statement was read today in the primary source (full text, a table, or the abstract).
- **UNVERIFIED (why)**: search snippet, secondary source, or a part of the paper I could not open.
- "Inference" marks my own reasoning. "My arithmetic" marks my own calculation.

Terms used in plain English:
- **CIT** (Concealed Information Test): show a person the real crime detail among several equally plausible wrong ones. Someone who knows the detail reacts differently to it.
- **Trajectory measure**: a measure of how a signal moves through time within one answer (cursor path, gaze over the first seconds, a brain wave's shape, a voice embedding frame by frame). A **static** measure is one number per answer (reaction time, mean skin response, mean pitch).
- **MD / AUC (mouse)**: maximum deviation and area between the actual cursor path and the straight line to the chosen answer. "AUC" in mouse work is a path area, not the ROC area. I write "ROC AUC" when I mean the classifier score.

---

## 1. How large are the effects of trajectory measures compared with static measures?

### Takeaway
No study I found shows that trajectory features clearly beat static measures under the same conditions. The largest CIT effects in the literature are still the physiological ones (P300 d* = 1.89, skin conductance 1.55; Meijer et al. 2014). Mouse-tracking studies report 78% to over 90% accuracy, but in the best-known one (Monaro et al. 2017), answer errors alone gave 77.5 to 85% in cross-validation. Without errors, the trajectory features gave only 70 to 77.5%. A 2024 mouse-tracking memory-detection study found that mouse-path effects were *smaller* than reaction-time effects. Every study here is small (20 to 66 people per model), and most compare guilty and innocent people between subjects.

### Cited Findings

**Physiological CIT benchmark (static and time-window measures)**
- Meta-analysis of laboratory mock-crime and personal-item CITs: mean d* = 1.55 for skin conductance response, 1.11 for respiration line length, 0.89 for heart rate and 1.89 for P300 amplitude. P300 beat skin conductance only in the personal-item paradigm, not in mock crimes. Motivation, number of questions, publication year and the inclusion of innocent participants moderated the skin-conductance effect. Only the type of paradigm moderated the P300 effect. **VERIFIED (PubMed abstract)**, [Meijer, klein Selle, Elber and Ben-Shakhar 2014, Psychophysiology 51(9), 879 to 904](https://pubmed.ncbi.nlm.nih.gov/24916920)
- Search snippets of the full text add: high motivation d = 1.66 vs low 1.33 for skin conductance; at least five questions d = 2.35 vs fewer than five 1.29 (from the earlier Ben-Shakhar and Elaad meta-analysis, as quoted there); and "even the least effective measure (HR) had an effect size of 0.89". **UNVERIFIED (search snippet of the article text; full text not opened)**, [same source](https://pubmed.ncbi.nlm.nih.gov/24916920)
- The RT-CIT effect (d of about 1.0) and its countermeasure meta-analysis are in the earlier note and are not repeated.

**Mouse tracking: faked identity (Monaro, Gamberini and Sartori 2017, PLOS ONE)**
- Design: 40 Italian participants (20 truth-tellers, 20 liars who over-learned a false identity), 32 yes/no identity questions (control, expected, unexpected) answered by moving the mouse in MouseTracker. Between-subjects. **VERIFIED (methods, full text)**, [Monaro et al. 2017](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0177851)
- Features: 13 candidates (errors, initiation time, RT, MD, path AUC, MD-time, x-flips, y-flips, y-position at time frames 18, 29 and 30, and their differences), each averaged over a person's 32 answers. Feature selection kept errors, path AUC, MD-time and Y29. **VERIFIED (methods and results text)**
- Validation: 10-fold cross-validation with the 40 people split into groups of 4 (so folds are split by person), then a new hold-out group of 20 Italians (10 and 10), then 20 German speakers (10 and 10) scored with the Italian model. Classifiers: Random Forest, Logistic, SVM, LMT. Reported accuracy range 90 to 95%. German sample: RF 95%, Logistic 100%, SVM 90%, LMT 95%. **VERIFIED (results text)**
- Ablation: dropping errors cut cross-validation accuracy to about 75% and test accuracy to about 70% (RF 70% and 65%, Logistic 77.5% and 70%, SVM 75% and 65%, LMT 75% and 70%). Errors alone gave RF 77.5% cross-validation and 100% test, Logistic 82.5% and 100%, SVM 80% and 95%, LMT 85% and 100%. The authors: "The major contribution in prediction accuracy comes from revealing errors to unexpected questions with mouse dynamic features fine tuning an already good classification." **VERIFIED (results text)**
- Unexpected questions carried the effect. Control questions alone could not separate the groups. Liars were still flagged on questions they answered truthfully (77.5 to 80%). **VERIFIED (results text)**
- Limitations the authors give: questions must be hand-crafted per identity, only two similar cultures were tested, and there is no direct comparison with a CIT. **VERIFIED (discussion)**

**Mouse tracking: concealed information (Valacich, Grimes and co-authors 2019, JAIS 20(1))**
- Design: mock theft vs benign task. 66 usable participants (30 concealing, 36 truthful; 5 refused the theft and 4 confessed, so they were dropped). Students, mean age 21.8. Online CIT screening questionnaire with one key item per person plus baseline items. Mouse paths were normalised into 101 time segments. Electrodermal activity was recorded at the same time. **VERIFIED (full text: sections 4.7, 5.3 to 5.9, Table 4)**, [Valacich et al. 2019 (AIS eLibrary PDF)](https://aisel.aisnet.org/cgi/viewcontent.cgi?article=1844&context=jais)
- Within-person (key vs baseline items, mixed-effects model) and between-person (concealing vs truthful on the key item, t-tests per segment). Concealers' paths differed from truthful paths in segments 1 to 9, 25 to 39 and 72 to 101 (p < .05, one-tailed). Speed on key items was "nearly twice as slow" as on baseline items (β = -0.028, t = -4.033, p < .001, R² = 0.169). **VERIFIED (results text)**
- Classification: a theory-driven decision-tree rule, not trained by machine learning, so there was no cross-validation. Mouse model: true-positive rate .733 for concealers and .833 for truthful participants, average accuracy 78.3%. Electrodermal model: .733 and .611 (Table 4 average .672), but the text says 62.7%. That is an internal inconsistency in the paper. **VERIFIED (Table 4 and text)**
- Limitations the authors give: a sanctioned, low-stakes theft; countermeasures not tested; a student sample; and H1 and H3 depend on the person moving the mouse soon after the question appears. **VERIFIED (section 6.3)**

**Mouse tracking in the autobiographical IAT (Behavior Research Methods 2024)**
- 58 students did a mock crime (stealing a credit card), then a mouse-tracked aIAT, within-subject. Mouse-path IAT effects (MAD, AD, path AUC, MD) were significant, but "significantly smaller than those calculated from RT". However, mouse metrics separated real from unreal events "while RT did not". I found no individual-level classification accuracy in the text. **VERIFIED (abstract and results text; the numeric effect sizes did not render in the scraped page)**, [The trajectory of crime, BRM 2024](https://link.springer.com/article/10.3758/s13428-024-02594-y)

**Arm-movement trajectories (Duran, Dale and McNamara 2010, Psychonomic Bulletin and Review 17, 486 to 491)**
- Participants answered yes or no to autobiographical statements, truthfully or falsely as instructed, by moving a Nintendo Wii Remote cursor on a projector screen. "Trajectory analyses ... show increased complexity in false responding relative to truthful responding, with the greatest difference in false yes answers," and the motor data "reveal greater strength of competition" beyond RT. **VERIFIED (PubMed abstract)**, [Duran et al. 2010](https://pubmed.ncbi.nlm.nih.gov/20702866)
- Table 1 total response time: false-yes 2,806 ms (SE 83), true-yes 1,996 (86), false-no 2,802 (115), true-no 2,408 (111). **UNVERIFIED (read in a search excerpt of the table; I inferred the column mapping from the header "Yes / No; False / True")**, [Springer page](https://link.springer.com/10.3758/PBR.17.4.486)
- Sample size: **not found**. Within-subject (instructed truth and lie trials).

**Eye tracking: gaze over time (Lancry-Dayan, Nahari, Ben-Shakhar and Pertzov 2018, JARMAC 7(2), 291 to 302)**
- During a short-term memory task with four faces, "participants' gaze was initially directed toward a personally familiar face, followed by a strong avoidance from it". The avoidance remained when participants were told to spread their gaze equally. Participants could only "partially" control the initial preference. A classifier and a signal-detection analysis gave "impressive detection efficiency". **VERIFIED (APA PsycNet abstract)**, [Lancry-Dayan et al. 2018](https://doi.org/10.1037/h0101821)
- The timing (attraction in the first second, avoidance after one second) and the 88% machine-learning accuracy come from later papers that cite it. **UNVERIFIED (secondary: Journal of Cognition 2026 and Scientific Reports 2026, both read)**, [Journal of Cognition](https://journalofcognition.org/articles/492); [Sci Rep 2026](https://www.nature.com/articles/s41598-026-55344-9)

**Eye tracking vs polygraph, same people (Scientific Reports 2026)**
- 39 participants (20 mock-theft "guilty", 19 innocent), each given both a polygraph CIT and an eye-tracking CIT in counterbalanced order. Eye tracking: 7 questions × 3 repetitions, with four images shown at once for 7.5 s. Features were mostly aggregate per slide (total, mean, min and max durations of fixations, visits and glances, counts, first-event duration, baseline-corrected pupil), normalised within each slide. **VERIFIED (methods, full text)**, [Sci Rep 2026](https://www.nature.com/articles/s41598-026-55344-9)
- Validation: GroupKFold with two held-out participants per fold (by person). Eye tracking 94.9% accuracy (SVM with RBF kernel). Polygraph with Lykken scoring 88.2% (15 of 17 per group), after 5 of 39 polygraph charts were excluded for countermeasures (deep breathing, finger and hand movement). The authors report no statistically significant difference between the methods. The seven stable features were totals and counts plus pupil, all aggregates, not time courses. **VERIFIED (abstract, results and discussion)**

**Keystroke dynamics (Monaro et al. 2018, Scientific Reports)**
- Same identity paradigm as the 2017 study, with answers typed in an edit box. About 95% accuracy reported. Training on 40 participants with 10-fold cross-validation, then a 20-person test set, then 151 people recruited online (86 liars, 65 truthful). On the online set, an alternative feature model scored RF 90%, Logistic 90.1%, SVM 90.1% and LMT 90.7%. Errors were "the most important predictor". Control questions alone gave chance accuracy (47.5% cross-validation, 50% test). **VERIFIED (abstract and results text)**, [Monaro et al. 2018](https://www.nature.com/articles/s41598-018-20462-6)

### Inferences
- In identity tasks, the large accuracies come mostly from the *task* (unexpected questions that force liars to compute an answer and so make errors), not from the trajectory geometry. The trajectory adds roughly 5 to 15 points on top of errors in Monaro 2017 (my arithmetic from the ablation numbers). That should be the expected size for a voice-trajectory feature too: an addition to a well-designed question, not a detector on its own.
- The only head-to-head comparisons in the same people (Valacich 2019: mouse vs electrodermal; Sci Rep 2026: gaze vs polygraph) favour the newer measure, but both have n of 66 or fewer, a single site, and no pre-registration I could see. Neither difference was shown to be statistically reliable (the 2026 study says it was not significant).
- P300 is itself a time-locked waveform measured in a latency window, so "P300 versus static" is not a clean contrast. Its d* of 1.89 is the best available ceiling for a time-locked recognition response. A spoken-answer measure would have to come near it to be worth using in a CIT.

### Gaps
- No meta-analysis of mouse-tracking or eye-tracking CIT accuracy was found.
- The sample size and effect sizes for Duran et al. 2010 were not reached.
- The numeric effect sizes of the 2024 BRM study did not render in the scrape.
- Lancry-Dayan 2018 primary numbers (AUC, timing) were not read, only the abstract.

---

## 2. Which trajectory features carried the effect?

### Takeaway
Three patterns recur across the motor, gaze and voice-load studies. First, **attraction toward the truthful answer** partway through the movement: curvature, larger deviation and x-position bias, strongest for false "yes". Second, **slowing**: longer time to the point of maximum deviation, and lower speed on key items. Third, **early capture then avoidance**: gaze goes to the familiar item in the first second, then away from it. Body-movement studies add that deception changes the *structure* of movement (less stable, more complex, measured by recurrence and entropy) even when the *amount* of movement is unchanged.

### Cited Findings
- Mouse, identity task: errors were the top predictor, then MD-time (time to maximum deviation), path AUC and y-position at time frame 29 of the normalised path. **VERIFIED (results text)**, [Monaro et al. 2017](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0177851)
- Mouse, CIT: concealers showed "more attraction toward the opposite answer" on key items. Between groups this appeared in three separate windows of the normalised path (segments 1 to 9, 25 to 39, 72 to 101 of 101), and key-item speed was about half of baseline speed. **VERIFIED (results text)**, [Valacich et al. 2019](https://aisel.aisnet.org/cgi/viewcontent.cgi?article=1844&context=jais)
- Wii arm movement: increased complexity in false answers, largest for false "yes". The authors read the curvature as "a truth-bias attractor that pulls processing off course". **VERIFIED for the abstract; the attractor wording is UNVERIFIED (search excerpt of the full text)**, [Duran et al. 2010](https://pubmed.ncbi.nlm.nih.gov/20702866)
- Motion capture of spontaneous lies (Duran, Dale, Kello, Street and Richardson 2013, Frontiers in Psychology 4:140): recurrence quantification analysis (percent recurrence, determinism) and multiscale entropy on Vicon body-motion time series. 28 participants analysed; after data loss, 26 deceptive and 21 truthful series (math-test and laptop-accident scenarios combined). Abstract: when deceptive, "continuous fluctuations of movement in the upper face, and somewhat in the arms, are characterized by dynamical properties of less stability, but greater complexity. For the upper face, these distinctions are present despite no apparent differences in the overall amount of movement." The authors say the two scenarios were pooled partly because of low statistical power, so their "claims are somewhat limited". The comparison is between series, not strictly within person. **VERIFIED (abstract, participants and data-preparation text; the numeric RQA results were not extracted)**, [Duran et al. 2013](https://escholarship.org/content/qt8tn0583n/qt8tn0583n.pdf)
- Gaze: initial attraction to the familiar face, then avoidance (Lancry-Dayan 2018, VERIFIED abstract). In a visual-detection task (Nahari et al. 2019), gaze preferred *familiar* faces (more fixations), but this preference "vanished" under countermeasure instructions, whereas the memory task's avoidance of familiar faces persisted. **VERIFIED (abstract)**, [Nahari, Lancry-Dayan, Ben-Shakhar and Pertzov 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6439126)
- In sequential CITs, relevant items drew fewer blinks and fixations but longer single fixations (Peth, Kim and Gamer 2013). **UNVERIFIED (secondary, cited in Sci Rep 2026)**, [Sci Rep 2026](https://www.nature.com/articles/s41598-026-55344-9)
- Pupil: in a 2026 multimodal familiarity study, "around 10% of participants showed large effect size (d > 0.8)" for pupil size in the familiar condition, and none did in the unfamiliar condition. Person-level effects were very uneven. **UNVERIFIED (search snippet of the PDF)**, [Wang et al. 2026, Birmingham repository](https://research.birmingham.ac.uk/files/296337144/WangS2026Multimodal.pdf)

### Inferences
- For speech, the closest analogues are: (a) *attraction*, meaning a spoken answer that starts toward the true answer and bends away, which would show as a mid-utterance change in phonetic or embedding direction, a restart, or a lengthened first syllable; (b) *slowing*, meaning onset latency and slower articulation of the key word; (c) *early capture then avoidance*, meaning a short orienting response to the key question followed by control. These are hypotheses for the voice version, not findings.
- Duran 2013 is the only deception study I found that used recurrence and entropy on a continuous behavioural signal. Its point, that structure changes while amount does not, is what a trajectory method adds over static averages. Its evidence base is small (47 series).

### Gaps
- No study reports *which time window* of a spoken answer carries the deception signal.
- Duran 2013's RQA and MSE effect sizes were not extracted.

---

## 3. Has anyone done the voice version: the time course of a spoken answer in a learned embedding space, compared within a person?

### Takeaway
I found no study that embeds repeated spoken CIT answers (or repeated truthful and deceptive answers) in a self-supervised speech model and compares their frame-by-frame trajectories within the same person. The parts exist separately. Embedding-trajectory methods are established for *audio deepfake* detection (2026), and they gain most on hard, cross-corpus tests. Within-subject deceptive-speech corpora exist (Columbia CXD). Spoken CITs exist, but they measure latency or eye movements, not voice acoustics. And a 2025 or 2026 comparison found wav2vec 2.0 acoustic embeddings near chance for deception.

### Cited Findings

**Embedding trajectories in speech (deepfake detection, not deception)**
- Trajectory dynamics in SSL latent space: a causal LSTM next-frame predictor trained on real speech only, on Wav2Vec2-Large-AntiDeepfake frames, compared with a global-average-pooling baseline on the same features "thus isolating the contribution of temporal modelling". "On near-domain benchmarks, static and dynamic approaches perform comparably. On harder cross-corpus benchmarks with diverse synthesis methods, trajectory dynamics provide substantial gains". The best EER on ASVspoof 2021 was 0.75%. Six benchmarks. **VERIFIED (arXiv abstract)**, [Weber 2026, arXiv 2608.13817](https://arxiv.org/abs/2608.13817)
- TRACE: training-free partial-deepfake detection from "the frame-level trajectory of frozen speech foundation model representations". Frames are L2-normalised and the chord distance between consecutive frames forms the "first-order dynamics" sequence. "First-order dynamics consistently outperform second". **UNVERIFIED (search highlight of the PDF; abstract page not opened)**, [TRACE, arXiv 2604.01083](https://arxiv.org/pdf/2604.01083)

**Deceptive speech with within-person structure**
- Columbia X-Cultural Deception corpus: "within-subject deceptive and non-deceptive speech". Each subject made up false answers for a random half of 24 biographical questions and pressed T or F while answering. Deep-learning experiments split speech into inter-pausal units (30,296 training, 1,514 validation and 7,574 test segments in the subset used). **UNVERIFIED (search highlights of the Interspeech 2017 and 2018 PDFs; accuracy numbers not read)**, [Interspeech 2017](https://cs.columbia.edu/speech/cxd/Papers/interspeech_deception17.pdf); [Interspeech 2018](https://cs.columbia.edu/speech/cxd/Papers/interspeech18.pdf)
- Concealed information in speech (ACL 2019): a corpus of professionals concealing technical information, with acoustic-prosodic and linguistic classifiers. **UNVERIFIED (ACL Anthology abstract snippet; design and results not read)**, [Hu 2019, ACL P19-1039](https://aclweb.org/anthology/P19-1039)
- MuDD: 130 participants, 690 minutes, Guilty Knowledge Test paradigm, with video, audio, GSR, PPG and heart rate. The authors state that "visual and auditory deception cues often lack stable cross-subject patterns", so GSR is used to teach the non-contact modalities. **VERIFIED (arXiv abstract)**. Per the HTML version, each participant has 20 dialogue clips (2 deceptive, 18 truthful) with a 10-class concealed-number label. **UNVERIFIED (search highlight)**, [Jiang et al. 2026, arXiv 2603.26064](https://arxiv.org/abs/2603.26064)
- Acoustic vs linguistic features (2025 or 2026 conference chapter): wav2vec 2.0 and acoustic features "fail to reliably distinguish deceptive from truthful speech, yielding balanced accuracies near random chance". Sentence-BERT text features did better, and adding wav2vec embeddings to them made performance worse. **UNVERIFIED (Springer abstract snippet; dataset and protocol not read)**, [Comparing Acoustic and Linguistic Features for Automated Deception Detection](https://link.springer.com/10.1007/978-3-032-37249-9_53)
- Nonlinear dynamic features for deceptive speech: 24 nonlinear-dynamics features "that show significant correlations to deception", classified with sparse Bayesian learning. **UNVERIFIED (Springer chapter snippet; corpus, sample and accuracy not read)**, [Applying SBL and Non-Linear Dynamics Features for Detecting Deception from Speech Signal](https://link.springer.com/chapter/10.1007/978-3-642-39678-6_22). A 2026 model (MFF-Net) combines a Gated-BiLSTM on acoustic-prosodic sequences with nonlinear dynamic features (fractal dimension, recurrence). **UNVERIFIED (MDPI snippet)**, [MFF-Net, Applied Sciences 16(8) 3660](https://mdpi.com/2076-3417/16/8/3660)
- Spoken CIT (Foucher and Huckauf 2026): latencies and gaze with a live questioner. Already in the earlier note. Its PLOS ONE abstract says deception "in response to verbal" questions was harder to read from eye movements than the viewing-phase effects. **UNVERIFIED for this wording (search snippet)**, [Foucher and Huckauf 2026](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0361498)
- A non-speech analogue: a 2026 "lie detector test for language models" applies the CIT contrast (correct option vs distractors) to a model's *internal* representations to recover a concealed answer. **UNVERIFIED (arXiv HTML snippet)**, [arXiv 2609.21996](https://arxiv.org/html/2609.21996). It shows the CIT logic transfers to embedding spaces, but in a model, not a human voice.

### Inferences
- The "voice mouse-tracking CIT" appears to be untested. Its design would follow from the mouse and gaze work: the same person answers "no" to the key item and to several matched irrelevant items. Each answer is embedded frame by frame. The test statistic compares the key item's trajectory (onset, curvature, early deviation, path length) against the spread of that person's irrelevant-item trajectories. This within-person comparison is what made the CIT work (Meijer 2014). It also sidesteps the cross-subject instability that MuDD and the wav2vec-near-chance result point to.
- The deepfake result (Weber 2026) is the strongest evidence that frame dynamics in an SSL space carry information that mean-pooling throws away, but only on hard cross-corpus tests. A deception study should therefore always report a pooled-embedding baseline on the same frames, as Weber did. Otherwise any gain cannot be credited to the trajectory.
- Repeated "no" answers to different items differ in their words (each names a different item), so a lexical confound sits inside the trajectory. The CIT gets around this by making every option equally plausible and rotating which is the key item across people. A voice version needs the same counterbalancing, or the items should be read out by the examiner so the answer is always the same word.

### Gaps
- No primary study embeds repeated CIT answers in a speech model. Absence in about six searches is not proof that none exists. Conference workshops (Interspeech ComParE deception, ICASSP) were not searched exhaustively.
- CXD and Hu 2019 accuracies and validation splits (speaker-independent or not) were not read.
- The protocol of the "acoustic near chance" chapter was not read, so it is unknown whether its features were pooled or frame-level.

---

## 4. What countermeasures defeat trajectory-based CITs?

### Takeaway
Countermeasures work by putting the "key-item response" onto the irrelevant items. In P300 tests, covertly responding to irrelevant items cut hit rates from 82% to 18% and from 92% to 50%. A redesigned protocol (the Complex Trial Protocol) resists this and can flag countermeasure users through their reaction times. For gaze, people can partly control the *early* look toward a familiar face, but not the *later* avoidance in a memory task. In a simpler visual task they could remove the effect entirely. Mouse-tracking and keystroke CITs have not been tested against informed countermeasures. Their own authors name the obvious one: wait before moving.

### Cited Findings
- P300, six-probe protocol: covert responses to irrelevant stimuli for each probe category reduced hit rates from 82% (guilty) to 18% (countermeasure group). Average RT told the groups apart, "but with overlap". One-probe protocol over 3 weeks: hit rate 92% in week 1. In week 2 (countermeasures), irrelevant-RT distributions did not overlap, so countermeasure use was detectable. In week 3, "the RT distributions resembled those of Week 1; test-beaters could not be" detected. Conclusion: P300 tests "may be readily defeated with simple countermeasures that can be easily learned". **VERIFIED (PubMed abstract)**, [Rosenfeld, Soskins, Bosh and Ryan 2004](https://pubmed.ncbi.nlm.nih.gov/15032986)
- The one-probe hit rate fell from 92% to 50% with countermeasures when bootstrapped amplitude differences were used. **UNVERIFIED (Rosenfeld's book chapter, search snippet)**, [Rosenfeld, Memory Detection chapter](https://groups.psych.northwestern.edu/rosenfeld/documents/MemoryDetection69-90.pdf)
- Complex Trial Protocol with eight irrelevant items: 100% hit rate with 8% false positives in the simple guilty and innocent groups, and it "is often able to detect simultaneous countermeasures". The most effective attack would be countermeasures on a *subset* of irrelevant items. **UNVERIFIED (search highlights of the PDF)**, [Hu, Hegeman, Landry and Rosenfeld 2012](https://groups.psych.northwestern.edu/rosenfeld/documents/PPIncreasingIRinP300_CTP.pdf)
- Gaze: avoidance of the familiar face persisted when participants were told to look at all faces equally. They could only "partially" control the initial preference. **VERIFIED (abstract)**, [Lancry-Dayan et al. 2018](https://doi.org/10.1037/h0101821). In a visual-detection task the familiarity preference "vanished" under countermeasure instructions. **VERIFIED (abstract)**, [Nahari et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6439126)
- Polygraph in the same people: 5 of 39 charts were excluded because the examiner saw physical countermeasures (deep breathing, finger and hand movements). Eye tracking needed no exclusions. **VERIFIED (results text)**, [Sci Rep 2026](https://www.nature.com/articles/s41598-026-55344-9)
- Mouse CIT: countermeasures were not tested. "H1 and H3 are contingent on the respondent moving the mouse very soon after seeing the question-and-answer options." The authors suggest a design that hides the question until the person starts dragging. **VERIFIED (section 6.3)**, [Valacich et al. 2019](https://aisel.aisnet.org/cgi/viewcontent.cgi?article=1844&context=jais)
- Keystroke: countermeasures were "not directly" tested. The authors argue that errors to unexpected questions are hard to avoid, because subjects "are already performing at their maximum level". **VERIFIED (discussion)**, [Monaro et al. 2018](https://www.nature.com/articles/s41598-018-20462-6)
- RT countermeasures (pooled d = 0.128) and practice effects (Hu 2012) are in the earlier note.

### Inferences
- A voice-trajectory CIT inherits the P300 weakness: a person can deliberately "react" to irrelevant items by pausing, stressing a word or hesitating, which spreads the key-item signature across all items. The CTP lesson carries over directly: use more irrelevant items, add a secondary task that the person must answer on every trial, and check the response-time and voice spread across irrelevant items as a countermeasure detector.
- Gaze results suggest that early, automatic parts of a response are harder to suppress than later, controlled parts, though not impossible to suppress (initial gaze was "partially" controllable). If this transfers to speech, the first 100 to 300 ms of the answer (onset, first-syllable trajectory) would be the most countermeasure-resistant window (inference, untested).
- Every study above used naive or briefly instructed participants. None tested trained, motivated test-beaters on a trajectory measure.

### Gaps
- No countermeasure study of mouse, keystroke or voice trajectories was found.
- The CTP numbers were read only in search highlights.

---

## 5. Cognitive load and stress: do vocal dynamics or trajectories add over static vocal features?

### Takeaway
Yes, modestly, in older signal-processing work, and only for load and stress, not deception. Under cognitive load, the slope, dispersion and duration of vowel formant trajectories change, and frame-based formant features matched or beat MFCC baselines. For stress, nonlinear Teager-energy features beat pitch and MFCC features on simulated and real stressed speech. Speaker normalisation was central in the load work. I found no study that used SSL embedding trajectories for cognitive load or stress, though trajectory-based biomarker work in depression detection reports a comparison with static pooling.

### Cited Findings
- Formants under cognitive load: "the slope, dispersion, and duration of vowel formant trajectories exhibit changes under different load conditions; slope and duration are found to be useful features in vowel-based classification." In 2-class and 3-class utterance tests on two databases, "the performance of frame-based formant features was comparable, if not better than, baseline MFCC features." **VERIFIED (abstract)**, [Yap, Epps, Ambikairajah and Choi 2011, EURASIP JASP 2011:219253](https://link.springer.com/article/10.1155/2011/219253). Accuracy numbers and the speaker split were not read (PDF not opened).
- Cognitive Load with Speech and EGG corpus, Interspeech 2014 challenge entry: formant frequencies "and their trajectories" and voice-source features carry load information, and "cognitive load level will affect individuals' speech patterns in different ways", which motivated a speaker-normalised i-vector system. **UNVERIFIED (search highlight of the PDF; results not read)**, [Van Segbroeck et al. 2014](http://sail.usc.edu/publications/files/IS2014_Challenge.pdf)
- Stress: three Teager energy operator (TEO) features were tested on simulated and actual stressed speech. "TEO-CB-Auto-Env feature outperforms traditional pitch" and MFCC features. In the 1998 conference version, pitch was the best of five linear features, and TEO-CB-Auto-Env beat it. Their figure reports a mean pairwise classification rate of 93.0% for TEO-CB-Auto-Env. The authors also note that "since speakers can differ in how they adjust speech features to convey stress, a combination of linear and nonlinear features may be needed". **UNVERIFIED (search highlights of the 2001 author PDF and of the ICSLP 1998 abstract page; the wording is the papers' own, but neither was opened, and the 93.0% figure comes from garbled OCR of a figure)**, [Zhou, Hansen and Kaiser 2001](https://crss.utdallas.edu/Publications/Zhou2001.pdf); [ICSLP 1998](https://isca-archive.org/icslp_1998/zhou98_icslp.html)
- Depression detection with "entropy-dominated temporal vocal dynamics": Shannon entropy, recurrence quantification, sample entropy, fractal and coupling biomarkers under "leakage-aware validation", compared with static pooling. Entropy features beat recurrence, coupling, sample-entropy and fractal features. **UNVERIFIED (arXiv snippet; the static vs dynamic ROC AUC values were cut off in the snippet; single independent author)**, [arXiv 2604.26998](https://arxiv.org/pdf/2604.26998)

### Inferences
- The load literature gives a speech mechanism for the "slowing" and "competition" seen in mouse paths: under load, articulatory movements (formant transitions) change slope and duration. A frame-level embedding trajectory should capture this without hand-made formant tracking. That is a plausible route for any voice-trajectory deception signal, through load, not through lying as such.
- Both load and stress papers stress speaker differences. Combined with Sporer and DePaulo's small pooled effects (earlier note), this argues again for within-person reference sets (a person's own irrelevant-item answers) and against cross-person classifiers.
- Load and stress also rise in honest suspects (Othello error, earlier note). A load-driven trajectory feature will not tell a stressed truth-teller from a liar unless the CIT's key-versus-irrelevant contrast within that person does that work.

### Gaps
- No study of SSL embedding trajectories for cognitive load or acute stress was found.
- The Yap 2011 and Van Segbroeck 2014 accuracies and validation (speaker-independent or not) were not read.
- No study links load-driven formant-trajectory change to deceptive answers specifically.
