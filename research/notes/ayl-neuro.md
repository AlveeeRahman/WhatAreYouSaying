# From the decision to lie to a change in the voice: what the neuroscience and physiology support

Research date: 2026-12-27. Literature review only. No code, no experiments.

## How to read this report

- Every number carries its source in brackets, for example [DePaulo 2003].
- Each reference in the list at the end is marked "read in full", "read in part (which parts)", "abstract only", "title only" or "secondary only". Anything I could not check against the source is marked UNVERIFIED.
- "Inference" marks a step that is my reasoning, not a finding from a paper.
- Tool notes: PubMed and some PMC pages refused automated fetches. I read abstracts through the Europe PMC REST API (fetched with Firecrawl) and converted open PDFs to text with pdftotext. WebFetch summaries were used only where I could not get the text, and I say so.

## Bottom line

1. Lying reliably adds executive work in the lab: working memory above all, plus response inhibition, conflict monitoring and, in social lies, perspective taking. This is a group-level finding from instructed lies. It is not specific to lying, it shrinks with practice, it differs between people, and countermeasures defeat it.
2. Extra executive load does change speech timing (pauses, filled pauses, disfluency, articulation rate, utterance length). The direction is not fixed because speakers trade off speed, length and quality. In real deception studies the timing cues are close to zero on average (response latency d = 0.02 over 32 estimates, filled pauses d = 0.00, silent pauses d = 0.01) [DePaulo 2003].
3. Sympathetic arousal most often raises F0 and sometimes lowers jitter. The best recent pooled estimate for F0 under stress is SMD 0.55, which falls to a non-significant 0.17 after a publication-bias correction [Veiga 2025]. Lies are told with slightly higher pitch on average (d = 0.21, 12 estimates) [DePaulo 2003], and even that may be inflated [Luke 2019].
4. The "8 to 12 Hz microtremor that vanishes under stress" has no physiological basis. The 8 to 12 Hz tremor Lippold described is a limb stretch-reflex oscillation [Lippold 1970]. Adrenaline makes that tremor larger, not smaller [Fellows 1986, Giddens 2013]. Laryngeal muscle spindles are absent or disputed [Loucks 2005, Hernández-Morato 2023]. Needle EMG of laryngeal muscles found no periodic component below 20 Hz [Shipp and Izdebski 1981, via Giddens 2013]. Every independent test of the commercial products found chance performance.
5. Cognitive load can be read from speech above chance in controlled tasks: 61.6% unweighted average recall (UAR) on a 3-class test set against 33.3% chance for the official baseline, and 68.9% for the winning system [Schuller 2014, Van Segbroeck 2014]. Per-speaker normalisation helped most.
6. The fatal break in the chain is specificity. Fear of being disbelieved, anxiety about the test and effortful honest recall produce the same load and arousal markers in truthful people [NRC 2003, Farah 2014]. No study shows a vocal marker that is caused by deception and not by these states.

## 1. Neural correlates of deception and what lying adds

### Meta-analytic findings

- Christ et al. (2009, Cerebral Cortex 19:1557-1566) pooled 12 fMRI studies with 173 foci (lie greater than truth). 10 of 13 deception regions overlapped activation maps for working memory, inhibitory control or task switching. Right middle frontal gyrus, right intraparietal and left middle frontal/precentral regions overlapped working memory only, which the authors read as the strongest link. Bilateral anterior insula, left inferior frontal gyrus and right anterior cingulate overlapped more than one executive function. Bilateral inferior parietal lobule did not overlap any of the three. Task switching overlap was minimal. [Christ 2009, read in part]
- Lisofsky et al. (2014, Neuropsychologia 61:113-122, DOI 10.1016/j.neuropsychologia.2014.06.001. Not NeuroImage, which I first searched under). 416 participants across 22 fMRI and 2 PET studies. Social interactive deception, compared with non-interactive deception, showed more activity in dorsal ACC, right temporo-parietal junction/angular gyrus and bilateral temporal pole. The authors read this as perspective taking, theory of mind and moral reasoning added to executive control. [abstract only]
- Farah et al. (2014, Nature Reviews Neuroscience 15:123-131) ran their own ALE meta-analysis: 321 foci from 28 contrasts in 23 studies. Consistent regions were bilateral dorsolateral and ventrolateral prefrontal cortex, inferior parietal lobule, anterior insula and medial superior frontal cortex. "No region was active in all (or nearly all) studies." [read in full]
- Yu et al. (2019, Neuroscience and Biobehavioral Reviews 104:43-55): 49 deception studies (61 contrasts, N = 991) against 28 false-memory studies (32 contrasts, N = 484). Both engaged frontoparietal regions, including left superior frontal gyrus. Deception showed more right superior temporal gyrus, right insula, left inferior parietal lobule and right superior frontal gyrus. The authors claim only "some evidence" of separation. [abstract only]
- Meier et al. (2021, PLoS One 16:e0248909): 45 studies, 127 experiments, 977 foci, 2,836 subjects. Seven clusters: bilateral insula, left superior frontal gyrus, bilateral supramarginal gyrus, bilateral medial frontal gyrus. They cite average task fMRI test-retest reliability of 0.397. [read in part: results, discussion, limitations, through a summarising fetch]
- Delgado-Herrera et al. (2021, Neuroscience 468:88-109): 59 contrasts. "Intention to lie" (the subject choosing to lie) was the component least often present in lab tasks. Tasks with high ecological validity recruited fewer areas (right insula, bilateral ACC). [abstract only]
- EEG: Leue and Beauducel (2019, Brain and Cognition 135:103564), k = 77 studies of the P3. The P3 indexes either recognition of salient items (larger P3) or mental effort (smaller P3). Legal-context tasks gave almost twice the effect of social tasks. Countermeasures reduced discrimination. [abstract only]
- Spence et al. (2004, Phil Trans R Soc B 359:1755-1762): truthful responding showed no area more active than lying, so truth may be the "baseline". [abstract only]
- Reaction times: Suchotzki et al. (2017, Psychological Bulletin 143:428-453), 114 studies, n = 3,307: lying is slower than truth-telling in computerised tasks, d = 1.049 (95% CI 0.930 to 1.169) after bias correction, with large heterogeneity. A further 17 studies (n = 348) showed RT measures are open to countermeasures. [abstract only]

### Critiques for individual use

- Confounds. In many paradigms lie trials differ from truth trials in response frequency, salience and memory, not only in honesty. Hakun et al. found more lateral prefrontal and parietal activation to the chosen number even when 3 of 3 subjects simply viewed it without lying. [Farah 2014, read in full]
- Specificity. Truth-telling can be the more effortful act in some conditions, so "truth telling could be mistakenly interpreted as deception". Emotional truths may look like lies. [Farah 2014]
- Individual accuracy. Single-subject accuracies ranged from 69% to 100%. In Kozel and colleagues' mock-crime test, sensitivity was 100% but 67% of participants with no mock crime were also classed as lying. With 1 liar in 101 people, that false-positive rate flags 68 people, so a positive result is right less than 1.5% of the time. [Farah 2014]
- Countermeasures. Ganis et al. (2011, NeuroImage 55:312-319): single-subject detection was 100% without countermeasures and 33% with covert finger and toe movements. [abstract only] For P300 concealed-information tests, hit rates fell from 82% to 18% in one protocol and from 92% to 50% in another [Rosenfeld 2004, abstract only].
- Practice and individual differences. Rehearsed and spontaneous lies use partly different networks [Ganis 2003, abstract only]. Frequent lying made lying easier in the Sheffield lie test [Verschuere 2011, abstract only]. Training erased the RT difference between lies and truths [Hu 2012, abstract only]. People who behaved honestly showed no extra control-related activity when they chose honesty. People who cheated showed more prefrontal control activity both when cheating and when they refrained [Greene and Paxton 2009, abstract only].
- Ecological validity. Lab lies are instructed, low-stakes and personally irrelevant [Farah 2014, Meier 2021, Delgado-Herrera 2021].

### What this implies about the processes lying adds

- Best supported: working memory (holding the false account and the truth), response inhibition or conflict monitoring (suppressing the prepotent true answer), and, in social lies, modelling the listener's beliefs [Christ 2009, Lisofsky 2014, Hu 2012].
- Weaker: an emotional component (insula, interpreted as threat or guilt) [Meier 2021 interpretation].
- None of these processes is unique to lying. All occur in honest effortful recall, in false memory and in anxious honest people. All are reduced by rehearsal and differ by person. Inference: a voice method can at most target the downstream effects of "extra executive load" and "extra arousal". It cannot target "lying" itself.

## 2. Speech production models and where extra load would show

### The models

- Levelt, Roelofs and Meyer (1999, Behavioral and Brain Sciences 22:1-38): staged and feed-forward. Conceptual preparation, then lexical selection, morphological and phonological encoding, phonetic encoding and articulation. The speaker monitors both internal and overt speech. Fluent speakers produce 2 to 3 words per second, and picture naming can start within 600 ms. [abstract only] Levelt's 1989 book "Speaking" is the full model, with a conceptualizer, formulator and articulator. Not read. UNVERIFIED in detail.
- DIVA (Guenther, Ghosh and Tourville 2006, Brain and Language 96:280-301. Tourville and Guenther 2011, Language and Cognitive Processes 26:952-981): a neural model of speech motor control with feedforward commands plus auditory and somatosensory feedback control, mapped onto premotor, motor, auditory, somatosensory cortex and cerebellum. [abstracts only]
- GODIVA (Bohland, Bullock and Guenther 2010, Journal of Cognitive Neuroscience 22:1504-1529): adds phonological sequence planning (left inferior frontal sulcus) and initiation and stepping through syllables (medial premotor cortex, basal ganglia, thalamus). [abstract only]

### Where extra executive load should appear (inference, from the models above)

- Conceptual preparation (message planning, suppressing the true answer, checking the story against what the listener knows). This is where lying adds work. Predicted outputs: longer response onset latency, more and longer silent pauses at clause boundaries, more filled pauses, shorter or simpler utterances.
- Formulation and monitoring. Load on the monitor predicts more repairs and restarts.
- Motor execution (DIVA level). This is largely automatic and not where executive load enters. Changes here are more likely to come from arousal acting on respiration and laryngeal tension (section 3) than from load.
- Neither DIVA nor GODIVA contains a deception-specific component. They give a map of where any load will surface, not a lie signature.

### Experimental evidence that load changes speech, and by how much

- Dual task, picture story-telling, N = 18: filled pauses and repetitions increased under divided attention [Oomen and Postma 2001, abstract only].
- Navigation dual task with and without time pressure, N = 32, 80 utterances each: the secondary task increased disfluencies, slowed articulation and increased filled pauses. Silent pauses depended on an interaction with time pressure: without time pressure, the secondary task reduced silent pauses because speakers gave up on careful, longer utterances [Müller 2001, read in part, the statistics did not survive text extraction].
- Young adults under dual task shortened sentences and simplified grammar. Older adults slowed down [Kemper 2003, abstract only].
- Disfluency rates rose with planning difficulty (director role, abstract figures) [Bortfeld 2001, abstract only].
- Repair disfluencies were linked to inhibition ability, N = 106 [Engelhardt 2013, abstract only].
- Tracking-task workload: some talkers raised amplitude and amplitude variability, lowered spectral tilt and F0 variability, and spoke faster. Formants did not change [Lively 1993, abstract only].
- Military simulator, 13 pilots: F0 rose about 7 Hz and intensity about 1 dB with load (12 Hz and 1.5 dB in the hardest phases), while F0 range fell about 5 Hz [Huttunen 2011, abstract only].
- Studies reported in Van Puyvelde et al. (2018), secondary only: Griffin and Williams (1987), N = 20, hardest task: F0 106.95 to 118.91 Hz, intensity 49.38 to 57.12 dB, word duration 384.81 to 338.80 ms. Rothkrantz et al. (2004), N = 108, Stroop with time pressure: F0 114.28 to 122.20 Hz, jitter 1.24% to 0.94%. Brenner et al. (1994), N = 17: F0 up about 2 Hz, intensity up about 1 dB. Scherer et al. (2002), N = 100: load raised speech rate and lowered energy below 500 Hz, but F0 rose with emotional load and not with cognitive load. Hecker et al. (1968), N = 5: F0 went up in some speakers and down in others.
- Conversation timing: gaps between turns are minimised in all 10 languages tested, and language means sit within 250 ms of the cross-language mean [Stivers 2009, abstract only]. Planning starts within about 0.5 s after the answer can be retrieved [Bögels 2015, abstract only]. Inference: onset latency in dialogue is sensitive to planning load, but it also depends on question type and turn structure.
- In computerised lie tasks the response-time cost of lying is large, d = 1.049 [Suchotzki 2017]. That is a button-press measure, not speech.

### What this means in deception studies

- DePaulo et al. (2003, Psychological Bulletin 129:74-118), 1,338 estimates of 158 cues [read in part: Tables 3, 4, 6, 8, 10 and the moderator text]:
  - Response latency d = 0.02 (k = 32, 95% CI -0.06 to 0.10)
  - Rate of speaking d = 0.07 (k = 23)
  - Silent pauses d = 0.01 (k = 15)
  - Filled pauses d = 0.00 (k = 16)
  - Non-ah speech disturbances d = 0.00 (k = 17)
  - Word and phrase repetitions d = 0.21 (k = 4)
  - Talking time d = -0.35 (k = 4)
  - Verbal and vocal uncertainty (rated) d = 0.30 (k = 10)
  - With identity-relevant motivation, response latency rose to d = 0.36 (not significant) and silent pauses to d = 0.38 (nearly significant). With instrumental (money) incentives, filled pauses and non-ah disturbances went slightly the other way (d = -0.14 and -0.17). Liars who are motivated may suppress disfluency.
  - The median absolute effect across all 88 cues was 0.10.
- Sporer and Schwandt (2006, Applied Cognitive Psychology 20:421-446), 41 studies and 9 paraverbal cues: pitch, response latency and speech errors were positively related to deception and message duration negatively. Effects were small and heterogeneous, and the authors caution practitioners. [abstract only, through a search snippet. Effect sizes not seen. UNVERIFIED]
- Vrij et al. (2008, Law and Human Behavior 32:253-265): telling the story in reverse order produced "many more cues to deceit" in 80 mock suspects and improved police observers' accuracy [abstract only]. Per-cue numbers not read.
- Kirchhübel (2013, PhD thesis, University of York), 10 plus 37 speakers: temporal measures looked more promising than acoustic ones, but interview type and question type changed liars' timing in conflicting ways, and "context appears to affect the speech of truth-tellers in similar ways to that of liars" [abstract read].

Summary for question 2: load reliably perturbs timing and fluency. Lying does not reliably produce that load in natural speech, and speakers adapt strategically, so the direction of change is not fixed.

## 3. The autonomic nervous system and the voice

### Mechanisms

- Phonation. Stress increases cricothyroid tension (raising F0) and subglottal pressure (raising loudness) [Van Puyvelde 2018, read in part, citing Kreiman and Sidtis 2011, which I did not read]. F0 rises about 3 to 6 Hz per cmH2O of subglottal pressure [Giddens 2013, read in part, citing its references 29 and 30].
- Cardiac coupling. Heart rate contributed 0.5% to 20% of vocal F0 perturbation (jitter) [Orlikoff and Baken, via Giddens 2013] and 11.8% of amplitude perturbation (shimmer) [Orlikoff, via Giddens 2013]. Secondary only.
- Respiration. Faster or irregular breathing shortens phrases between breaths and misplaces breath pauses, which changes articulation rate and timing [Van Puyvelde 2018]. Sympathetic bronchodilation is predicted to raise lung volume, F0 and voice onset time [Giddens 2013, prediction, not a finding]. In concealed-information tests, respiration suppression to recognised items gives d = 1.11 [Meijer 2014, abstract only].
- Saliva. Sympathetic arousal suppresses salivation. This is the basis of the historical "dry rice" ordeal [Farah 2014, Box 1]. I found no study that measured its acoustic effect in deception.
- The ACC sits between arousal regulation and vocal control. Van Puyvelde et al. propose that F0 level and jitter track bottom-up arousal while a narrower F0 range tracks top-down control. This is a hypothesis, labelled as such by the authors.

### Empirical findings and effect sizes

- Giddens et al. (2013, Journal of Voice 27:390.e21-29), more than 50 studies: an increase in F0 is the most common effect in well-controlled trials, but "the trend is not universal". Reduced jitter is reported less often. Stress type, gender and baseline autonomic tone may explain the "primarily equivocal findings". One counterexample: in a public-speaking task (54 women), F0 and intensity fell. In a double-blind cold-pressor study with propranolol (12 adults), the only significant findings were more jitter under beta-blockade and faster speech under cold pressor in the placebo group. The review reports no pooled effect sizes. [read in part, OCR copy]
- Van Puyvelde et al. (2018, Frontiers in Psychology 9:1994): the strongest F0 rises come from real emergencies, for example one pilot going from 123.9 to 200.1 Hz mean F0 before a crash. Acute stress tended to lower jitter and shimmer, against intuition. Many authors say voice stress analysis "is highly limited by large interindividual differences". They excluded lie-detection studies. No pooled effect sizes. [read in part: methods, results tables 2, 5, 6 and 7, discussion]
- Veiga et al. (2025, Stress and Health 41:e70112), 10 studies, 1,148 observations, 2010 to 2024: F0 rose after stress, SMD 0.55 (95% CI 0.30 to 0.80), I² = 69.2%. Trim-and-fill reduced it to SMD 0.17 (95% CI -0.15 to 0.49, not significant). Women: SMD 0.71. Spontaneous speech: SMD 0.79. Men and read speech: not significant. [abstract only]
- Pisanski, Nowak and Sorokowski (2016, Physiology and Behavior 163:234-238), exam stress: mean and minimum F0 rose. Cortisol rose 74% on average (range 0% to 270%). F0 rose on average only when cortisol more than doubled. [abstract only]
- Pisanski et al. (2018, Hormones and Behavior 106:52-61), Trier Social Stress Test, N = 80: "sizeable" rises in mean, minimum and variability of F0, but cortisol and skin temperature only weakly predicted the F0 change within a person. [abstract only]
- Mendoza and Carballo (1998, Journal of Voice 12:263-273), N = 82: F0 rose. Discrepancy: the abstract says jitter and shimmer increased, but both Giddens 2013 and Van Puyvelde 2018 report that this study found jitter and shimmer decreased. I could not read the full paper to settle it. UNVERIFIED.
- Deception-specific: pitch d = 0.21 (k = 12, 95% CI 0.08 to 0.34) and vocal tension d = 0.26 (k = 10). Pitch rose only when liars were motivated (d = 0.59 against -0.02 without incentive) and was d = 0.67 under identity-relevant motivation [DePaulo 2003]. Streeter et al. (1977), 32 men: mean F0 higher when lying [abstract only]. Kirchhübel and Howard (2013), 10 speakers: no significant link between deception and F0, amplitude or F1 to F3 [abstract only]. Luke (2019) shows by simulation that publication bias and low power may greatly inflate deception-cue effect sizes [abstract only].

Summary for question 3: arousal raises F0 on average, by a small to moderate and possibly inflated amount, with large individual and sex differences and weak coherence with hormonal stress markers. Jitter and shimmer effects are inconsistent in direction.

## 4. The "microtremor" claim

- The claim. Vendors say an 8 to 14 Hz microtremor exists in the unstressed voice and is absent under stress [vendor claims as described in Giddens 2013]. The NRC (2003) describes the theory behind the Computer Voice Stress Analyzer as detecting "physiological microtremors in muscles in the voice mechanism that are associated with deception" [NRC 2003, chapter 6, read in part].
- The primary physiology. Lippold (1970, Journal of Physiology 206:359-382) studied the outstretched finger. A step displacement set off oscillations at the same frequency as physiological tremor, and cooling, warming and an arterial cuff changed both in the same way. He concluded that "physiological tremor in the 8-12 c/s band is due to oscillation in the stretch reflex servo-loop". [abstract only] Nothing in it concerns the larynx or stress.
- Stress makes physiological tremor larger. Adrenaline infused to physiological plasma levels increased finger tremor amplitude [Fellows 1986, abstract only]. Titles of earlier work state the same effect [Marsden and Meadows 1968, Foley, Marsden and Owen 1967, titles only]. Giddens et al. write that the vendors' premise "appears to contradict the well-documented, enhanced physiological tremor during stress that is relieved by beta-adrenergic blocking agents".
- The larynx may lack the reflex loop. A stretch-reflex oscillation needs muscle spindles. Loucks et al. (2005, Journal of Applied Physiology 99:922-930) note "the absence of laryngeal muscle spindles in animals and conflicting findings regarding their existence in humans". In 10 adults, displacing the thyroid cartilage produced no EMG response in thyroarytenoid or cricothyroid [abstract only]. A 2023 review says the question has had "variable findings" for over two centuries [Hernández-Morato 2023, abstract only].
- Direct test. Shipp and Izdebski (1981, Journal of Forensic Sciences 26:501-505) inserted hooked-wire electrodes into laryngeal muscles and found "no periodic component of muscle contraction below 20 Hz" [described by Giddens 2013]. A second summary says sustained-vowel macrotremor ran 4.7 to 6.6 Hz in singers and 3 to 10 Hz in people with voice disorders [secondary summary reprinted on polygraph.org]. Primary paper not read.
- Tests of the products:
  - PSE (Psychological Stress Evaluator): stress versus no-stress judgements by trained examiners were no better than 52% [Hollien 1987, via Giddens 2013. The abstract says "only at chance levels"]. Correlations of PSE output with other psychological and physiological measures were "very poor" in 106 volunteers [Fuller 1984, abstract only].
  - CVSA (Computer Voice Stress Analyzer): hit rates about 50% to 65% with false-positive rates "just as high, often higher", which is chance [Hollien 2008, abstract only]. A Department of Defense study found that CVSA scores "did not reflect the acute stress" measured biochemically and physiologically [Meyerhoff et al. 2000, via NRC 2003].
  - LVA (Layered Voice Analysis): hit rates 42% to 56% and false positives 40% to 65% [Harnsberger 2009, abstract only].
  - TrusterPro: invalid for guilty knowledge, while skin conductance, respiration and cardiovascular measures in the same people reached hit rates above 90% [Gamer 2006, abstract only].
  - Field test in a jail, 319 arrestees, urine tests as ground truth: deceptive answers were caught 21% of the time by LVA and 8% by CVSA. Truthful answers were cleared 95% and 90% of the time. Overall about 50% [Damphousse 2007, through the NIJ summary article. Full report not read].
  - NRC (2003): "little or no scientific basis for the use of the computer voice stress analyzer or similar voice measurement instruments as an alternative to the polygraph".

Verdict: unsupported at every link. The tremor is a limb reflex phenomenon. Stress raises it. The laryngeal reflex loop may not exist. The products fail.

## 5. Cognitive load in speech: corpora and how well it can be read

- Interspeech 2014 Computational Paralinguistics Challenge, Cognitive Load Sub-Challenge [Schuller 2014, read in part: corpus, baseline, normalisation and conclusion sections]:
  - Corpus: "Cognitive Load with Speech and EGG" (the paper spells it both CLSE and CSLE), 26 native Australian English speakers (20 male, 6 female), close-talk microphone at 16 kHz, with electroglottograph. Built by Yap and colleagues (the corpus reference is Yap's thesis, "Speech production under cognitive load: Effects and classification". Year not checked).
  - Tasks: reading span (read possibly illogical sentences, judge them, remember letters, load L1 to L3 set by sentence position), Stroop with time pressure (0.8 s to respond at high load), Stroop with a tone-counting dual task. Load levels were defined by task, and subjective ratings differed significantly between levels.
  - Baseline: 3-class UAR 63.2% on development data and 61.6% on test data, against chance 33.3%. Per task on test: reading 61.5%, Stroop time pressure 66.7%, Stroop dual task 56.9%.
  - Per-speaker normalisation raised development UAR to 69.4%, against 61.7% with training-set normalisation. It was not allowed in the official baseline because test speakers were unlabelled.
- Winner: Van Segbroeck et al. (2014, Interspeech, pp. 751-755), speaker-normalised i-vectors plus prosody and phone-rate features. Fused UAR 77.5% on development data and 68.9% on test data [read in part: results tables and feature analysis]. As load rose, mean F0 rose in both Stroop tasks, speech got louder in the time-pressure Stroop, and silences got shorter and more variable in the dual-task Stroop.
- Huckvale (2014, Interspeech): some configurations reached 100% on development Stroop subsets with no benefit on the test set. Results "confirm the importance of building speaker dependent systems" [read in part: abstract and introduction].
- Yap et al. (2010, Interspeech, pp. 2022-2025): dynamic formant features beat MFCC features by 12% relative on the Stroop data [abstract only, through the ISCA page]. Yap et al. (2015, Speech Communication 72:74-95) on voice source features: title only, content UNVERIFIED.

How well load can be read: well above chance for scripted, within-task, 3-level contrasts in 26 speakers. Accuracy drops on unseen speakers and gains most from speaker normalisation. Nothing here shows transfer to spontaneous conversation, to load caused by lying, or to stakes.

## 6. The key confound: honest people under stress or load

- NRC (2003, executive summary, read in part): "psychological states often associated with deception (e.g., fear of being judged deceptive) do tend to affect the physiological responses that the polygraph measures, these same states can arise in the absence of deception". Also: "truthful examinees who are believed to be guilty ... may show emotional and physiological responses in polygraph test situations that mimic the responses that are expected of deceptive individuals."
- Othello error: Ekman's term (Telling Lies, 1985) for reading a truthful person's fear of being disbelieved as a sign of lying [book not read. Definition through secondary sources, UNVERIFIED wording].
- Truth can be harder than a rehearsed lie, and emotional truths can look like lies [Farah 2014]. Truth-tellers' timing changes with interview context in the same way as liars' [Kirchhübel 2013].
- People judge lies at 54% accuracy (47% of lies and 61% of truths correctly classified), over 206 documents and 24,483 judges. Audible lies are judged more accurately than visible ones [Bond and DePaulo 2006, abstract only].
- Attempts to separate deception from arousal:
  - Concealed Information Test (CIT). It asks about crime details that only a guilty person would recognise, compared with matched control items within the same person. It detects recognition (orienting), not lying. Lab effect sizes: skin conductance d = 1.55, respiration d = 1.11, heart rate d = 0.89, P300 d = 1.89 [Meijer 2014, abstract only]. Electrodermal GKT d = 1.55 overall and 2.09 for mock crimes [Ben-Shakhar and Elaad 2003, abstract only]. Weaknesses: countermeasures [Rosenfeld 2004], and the need for details that an innocent person cannot know.
  - Cognitive approach (imposing load, asking for more detail, unexpected questions). It assumes truth-tellers have spare capacity and liars do not. Reported accuracy 71% against 56% for standard interviews [Vrij, Fisher and Blank 2017, via search snippet, UNVERIFIED]. A re-analysis judged the advantage "much smaller than previously claimed" [Levine, Blair and Carpenter 2018, via search snippet, UNVERIFIED]. Reviews say its cognitive mechanisms are untested [Blandón-Gitlin 2014, abstract only] and call for a working-memory model of both lies and truths [Sporer 2016, abstract only].
  - Neural "Will versus Grace": honest people showed no extra control activity, while cheaters showed it even when honest [Greene and Paxton 2009]. A control-load marker would therefore flag dishonest people on their honest trials too.
- Conclusion for question 6: no study I found separates deception from arousal or load using the voice. The only design that partly breaks the confound is the within-person CIT logic, and its strong results come from autonomic and EEG measures, not voice. The one voice test inside a CIT design used a commercial analyser and failed [Gamer 2006].

## 7. The causal chain in words

Key: WELL = well supported, WEAK = weakly supported, NONE = unsupported.

```
[A] Person decides to lie
   |
   |-- A1 --> [B] Extra executive work: working memory, inhibition of the
   |          true answer, conflict monitoring, modelling the listener
   |          WELL at group level in lab (Christ 2009, Lisofsky 2014,
   |          Yu 2019, Meier 2021, Suchotzki 2017 RT d = 1.05).
   |          WEAK for an individual and not specific (Farah 2014,
   |          Ganis 2011, Verschuere 2011, Hu 2012, Greene and Paxton 2009).
   |
   |-- A2 --> [C] Sympathetic arousal (fear of detection, guilt)
   |          WEAK as a consequence of lying. Arousal happens, but the
   |          same arousal arises without lying (NRC 2003, Farah 2014).
   |          In CIT designs it tracks recognition, not lying (Meijer 2014).
   |
[B] -- B1 --> [D] Speech planning changes: onset latency, silent and filled
   |          pauses, repairs, simpler or shorter utterances, rate changes
   |          WELL that load perturbs these (Oomen and Postma 2001,
   |          Müller 2001, Kemper 2003, Bortfeld 2001, Engelhardt 2013).
   |          Direction and size depend on task and strategy (Müller 2001,
   |          Lively 1993 against Kemper 2003).
   |
[C] -- C1 --> [E] Respiratory and laryngeal set-point changes: cricothyroid
   |          tension, subglottal pressure, breathing pattern
   |          WELL as physiology (Giddens 2013, Van Puyvelde 2018).
   |
[E] -- E1 --> [F] Acoustic change: higher mean and minimum F0, louder,
   |          sometimes lower jitter and shimmer
   |          WEAK to moderate. F0 SMD 0.55, falling to 0.17 after bias
   |          correction (Veiga 2025). Large individual and sex differences.
   |          Weak coherence with cortisol (Pisanski 2016, 2018).
   |          Jitter direction inconsistent (Giddens 2013, Mendoza and
   |          Carballo 1998 discrepancy).
   |
[C] -- C2 --> [G] Loss of an 8 to 12 Hz laryngeal microtremor
              NONE. The tremor is a limb stretch reflex (Lippold 1970).
              Adrenaline enlarges it (Fellows 1986). Laryngeal spindles are
              absent or disputed (Loucks 2005, Hernández-Morato 2023). No
              laryngeal EMG periodicity below 20 Hz (Shipp and Izdebski 1981).
              Devices at chance (Hollien 1987, 2008, Harnsberger 2009,
              Damphousse 2007, Gamer 2006, NRC 2003).

End-to-end links (the ones a lie detector actually needs):
  A --> D in real deception: WEAK to null. Latency d = 0.02, pauses about
        0, rate d = 0.07 (DePaulo 2003). Context-dependent and shared with
        truth-tellers (Kirchhübel 2013).
  A --> F in real deception: WEAK. Pitch d = 0.21 and only when motivated
        (DePaulo 2003). Null in Kirchhübel and Howard 2013. Possibly
        inflated (Luke 2019).
  D or F --> "this person is lying" (reverse inference): NONE. Load and
        arousal have many honest causes (NRC 2003, Othello error, Farah
        2014 base-rate example, Bond and DePaulo 2006).
```

## 8. Which links a voice method could exploit with a within-speaker comparison

Exploitable, with honest labels:

1. B1 (load to timing and fluency). Compare a speaker's onset latency, pause durations, filled pauses and repairs on one answer against the same speaker's answers to matched, low-stakes questions. Evidence that this works for load: speaker normalisation lifted challenge development UAR from 61.7% to 69.4% [Schuller 2014], and the best systems were speaker-normalised or speaker-dependent [Van Segbroeck 2014, Huckvale 2014]. What it measures is "relative planning load", not lying.
2. E1 (arousal to F0 and intensity). Compare F0 level, F0 minimum, F0 range and intensity against the same speaker's own baseline. Individual baselines matter because effects vary by sex and speech type [Veiga 2025] and by the size of each person's stress response [Pisanski 2016]. What it measures is "relative arousal", not lying.
3. CIT-structured questioning. Ask about critical items mixed with matched control items, and compare voice timing and respiration-linked features on critical against control items within the same speaker. This is the only design where a within-speaker difference points to knowledge and not to general fear, because an innocent speaker cannot tell which item is critical. Physiological CIT measures are strong in the lab [Meijer 2014], but a voice-based CIT using acoustic features (not a commercial analyser) appears untested. That is an open, testable gap. Countermeasures remain a risk [Rosenfeld 2004].

Not exploitable:

- G (microtremor): no physiological basis.
- Any cross-speaker threshold on F0, jitter or pauses: individual differences are larger than the deception effects.
- Any single-answer verdict of "lie": a within-speaker comparison does not remove the Othello confound when an innocent person fears one specific question more than the others. Only CIT-style item matching partly addresses that.

Inference for the library design: report word-aligned, speaker-relative load and arousal indicators, with uncertainty, and never output "lie" or "truth". Test the CIT-style voice hypothesis as research, with pre-registered within-speaker contrasts and innocent-but-informed control groups.

## Search log (abridged)

All on 2026-12-27. Built-in WebSearch: Christ 2009 meta-analysis, Lisofsky 2014, Farah 2014, Ganis 2011 countermeasures, Damphousse 2007 voice stress jail, Shipp and Izdebski 1981, Lippold 1970, Sporer and Schwandt 2006, DePaulo 2003 effect sizes, Interspeech 2014 cognitive load, Yap voice source, Vrij Fisher Blank 2017, Othello error, NRC 2003 voice stress, Giddens 2013 full text, laryngeal muscle spindles, PSE microtremor critique, Goldman-Eisler pauses, Müller 2001, concealed information test voice. Europe PMC REST API through Firecrawl: title and ID queries for every "abstract only" item below. Full text read through Firecrawl or pdftotext: Farah 2014, DePaulo 2003 (part), Van Puyvelde 2018 (part), Giddens 2013 OCR copy (part), NRC 2003 executive summary and chapter 6 voice-stress section, Schuller 2014, Van Segbroeck 2014 (part), Huckvale 2014 (part), Müller 2001 (part), Kirchhübel 2013 abstract, NIJ article on Damphousse 2007.

## References with reading status

Neuroscience of deception
1. Christ SE, Van Essen DC, Watson JM, Brubaker LE, McDermott KB (2009). The contributions of prefrontal cortex and executive control to deception: evidence from activation likelihood estimate meta-analyses. Cerebral Cortex 19:1557-1566. Read in part (methods counts, results overlap, discussion, through PMC full text with a summarising fetch. The "12 studies", "173 foci" and "10 of 13" figures were checked as verbatim quotes).
2. Lisofsky N, Kazzer P, Heekeren HR, Prehn K (2014). Investigating socio-cognitive processes in deception: a quantitative meta-analysis of neuroimaging studies. Neuropsychologia 61:113-122. Abstract only.
3. Farah MJ, Hutchinson JB, Phelps EA, Wagner AD (2014). Functional MRI-based lie detection: scientific and societal challenges. Nature Reviews Neuroscience 15:123-131. Read in full.
4. Ganis G, Rosenfeld JP, Meixner J, Kievit RA, Schendan HE (2011). Lying in the scanner: covert countermeasures disrupt deception detection by functional magnetic resonance imaging. NeuroImage 55:312-319. Abstract only.
5. Ganis G, Kosslyn SM, Stose S, Thompson WL, Yurgelun-Todd DA (2003). Neural correlates of different types of deception: an fMRI investigation. Cerebral Cortex 13:830-836. Abstract only.
6. Yu J, Tao Q, Zhang R, Chan CCH, Lee TMC (2019). Can fMRI discriminate between deception and false memory? Neuroscience and Biobehavioral Reviews 104:43-55. Abstract only.
7. Meier SK, Ray KL, Mastan JC, Salvage SR, Robin DA (2021). Meta-analytic connectivity modelling of deception-related brain regions. PLoS One 16:e0248909. Read in part (results, discussion, limitations, through a summarising fetch).
8. Delgado-Herrera M, Reyes-Aguilar A, Giordano M (2021). What deception tasks used in the lab really do. Neuroscience 468:88-109. Abstract only.
9. Leue A, Beauducel A (2019). A meta-analysis of the P3 amplitude in tasks requiring deception in legal and social contexts. Brain and Cognition 135:103564. Abstract only.
10. Spence SA et al. (2004). A cognitive neurobiological account of deception. Philosophical Transactions of the Royal Society B 359:1755-1762. Abstract only.
11. Suchotzki K, Verschuere B, Van Bockstaele B, Ben-Shakhar G, Crombez G (2017). Lying takes time: a meta-analysis on reaction time measures of deception. Psychological Bulletin 143:428-453. Abstract only.
12. Greene JD, Paxton JM (2009). Patterns of neural activity associated with honest and dishonest moral decisions. PNAS 106:12506-12511. Abstract only.
13. Verschuere B, Spruyt A, Meijer EH, Otgaar H (2011). The ease of lying. Consciousness and Cognition 20:908-911. Abstract only.
14. Hu X, Chen H, Fu G (2012). A repeated lie becomes a truth? Frontiers in Psychology 3:488. Abstract only.
15. Rosenfeld JP, Soskins M, Bosh G, Ryan A (2004). Simple, effective countermeasures to P300-based tests of detection of concealed information. Psychophysiology 41:205-219. Abstract only.
16. Meijer EH, klein Selle N, Elber L, Ben-Shakhar G (2014). Memory detection with the Concealed Information Test: a meta analysis. Psychophysiology 51:879-904. Abstract only.
17. Ben-Shakhar G, Elaad E (2003). The validity of psychophysiological detection of information with the Guilty Knowledge Test: a meta-analytic review. Journal of Applied Psychology 88:131-151. Abstract only.

Speech production and load
18. Levelt WJM, Roelofs A, Meyer AS (1999). A theory of lexical access in speech production. Behavioral and Brain Sciences 22:1-38. Abstract only.
19. Levelt WJM (1989). Speaking: From Intention to Articulation. MIT Press. Not read. UNVERIFIED.
20. Guenther FH, Ghosh SS, Tourville JA (2006). Neural modeling and imaging of the cortical interactions underlying syllable production. Brain and Language 96:280-301. Abstract only.
21. Tourville JA, Guenther FH (2011). The DIVA model: a neural theory of speech acquisition and production. Language and Cognitive Processes 26:952-981. Abstract only.
22. Bohland JW, Bullock D, Guenther FH (2010). Neural representations and mechanisms for the performance of simple speech sequences. Journal of Cognitive Neuroscience 22:1504-1529. Abstract only.
23. Lively SE, Pisoni DB, Van Summers W, Bernacki RH (1993). Effects of cognitive workload on speech production. JASA 93:2962-2973. Abstract only.
24. Huttunen K, Keränen H, Väyrynen E, Pääkkönen R, Leino T (2011). Effect of cognitive load on speech prosody in aviation. Applied Ergonomics 42:348-357. Abstract only.
25. Kemper S, Herman RE, Lian CH (2003). The costs of doing two things at once for young and older adults. Psychology and Aging 18:181-192. Abstract only.
26. Bortfeld H, Leon SD, Bloom JE, Schober MF, Brennan SE (2001). Disfluency rates in conversation. Language and Speech 44:123-147. Abstract only.
27. Oomen CC, Postma A (2001). Effects of divided attention on the production of filled pauses and repetitions. JSLHR 44:997-1004. Abstract only.
28. Müller C, Großmann-Hutter B, Jameson A, Rummer R, Wittig F (2001). Recognizing time pressure and cognitive load on the basis of speech: an experimental study. UM2001, Springer, pp. 24-33. Read in part (method and results text. Test statistics were not legible in the extracted text).
29. Engelhardt PE, Nigg JT, Ferreira F (2013). Is the fluency of language outputs related to individual differences in intelligence and executive function? Acta Psychologica 144:424-432. Abstract only.
30. Stivers T et al. (2009). Universals and cultural variation in turn-taking in conversation. PNAS 106:10587-10592. Abstract only.
31. Bögels S, Magyari L, Levinson SC (2015). Neural signatures of response planning occur midway through an incoming question in conversation. Scientific Reports 5:12881. Abstract only.
32. Goldman-Eisler F (1968). Psycholinguistics: Experiments in Spontaneous Speech. Not read. Pause-planning claims only through secondary search snippets. UNVERIFIED. Not used for any number above.

Autonomic physiology and voice
33. Giddens CL, Barron KW, Byrd-Craven J, Clark KF, Winter AS (2013). Vocal indices of stress: a review. Journal of Voice 27:390.e21-29. Read in part (OCR copy: introduction physiology, "Tremor modulation and lie detection", stress studies, summary).
34. Van Puyvelde M, Neyt X, McGlone F, Pattyn N (2018). Voice stress analysis: a new framework for voice and effort in human performance. Frontiers in Psychology 9:1994. Read in part (methods, results with tables 2, 5, 6, 7, discussion).
35. Kreiman J, Sidtis D (2011). Foundations of Voice Studies. Wiley-Blackwell. Not read. Cited only through Van Puyvelde 2018. UNVERIFIED.
36. Veiga DL, Almeida TM, Uchida RR, Cordeiro Q (2025). The fundamental frequency of voice as a potential stress biomarker: a systematic review and meta-analysis. Stress and Health 41:e70112. Abstract only.
37. Pisanski K, Nowak J, Sorokowski P (2016). Individual differences in cortisol stress response predict increases in voice pitch during exam stress. Physiology and Behavior 163:234-238. Abstract only.
38. Pisanski K et al. (2018). Multimodal stress detection: testing for covariation in vocal, hormonal and physiological responses to Trier Social Stress Test. Hormones and Behavior 106:52-61. Abstract only.
39. Mendoza E, Carballo G (1998). Acoustic analysis of induced vocal stress by means of cognitive workload tasks. Journal of Voice 12:263-273. Abstract only. Jitter and shimmer direction disputed between the abstract and two reviews. UNVERIFIED.
40. Secondary only, through Van Puyvelde 2018: Hecker et al. 1968 (JASA 44:993-1001), Griffin and Williams 1987, Rothkrantz et al. 2004, Brenner et al. 1994, Scherer et al. 2002. Through Giddens 2013: Orlikoff and Baken, Orlikoff, Dietrich and Abbott 2012.

Microtremor and voice stress products
41. Lippold OCJ (1970). Oscillation in the stretch reflex arc and the origin of the rhythmical, 8-12 c/s component of physiological tremor. Journal of Physiology 206:359-382. Abstract only.
42. Fellows IW, Macdonald IA, Wharrad HJ, Birmingham AT (1986). Low plasma concentrations of adrenaline and physiological tremor in man. JNNP 49:396-399. Abstract only.
43. Marsden CD, Meadows JC (1968). J Physiol 194:70-71P. Foley TH, Marsden CD, Owen DA (1967). J Physiol 189:65-66P. Titles only.
44. Loucks TM, Poletto CJ, Saxon KG, Ludlow CL (2005). Laryngeal muscle responses to mechanical displacement of the thyroid cartilage in humans. Journal of Applied Physiology 99:922-930. Abstract only.
45. Hernández-Morato I, Yu VX, Pitman MJ (2023). A review of the peripheral proprioceptive apparatus in the larynx. Frontiers in Neuroanatomy 17:1114817. Abstract only.
46. Shipp T, Izdebski K (1981). Current evidence for the existence of laryngeal macrotremor and microtremor. Journal of Forensic Sciences 26:501-505. Secondary only (Giddens 2013, and a summary reprinted on polygraph.org).
47. Hollien H, Geison L, Hicks JW (1987). Voice stress evaluators and lie detection. Journal of Forensic Sciences 32:405-418. Abstract only.
48. Hollien H, Harnsberger JD, Martin CA, Hollien KA (2008). Evaluation of the NITV CVSA. Journal of Forensic Sciences 53:183-193. Abstract only.
49. Harnsberger JD, Hollien H, Martin CA, Hollien KA (2009). Stress and deception in speech: evaluating layered voice analysis. Journal of Forensic Sciences 54:642-650. Abstract only.
50. Damphousse KR et al. (2007). Assessing the validity of voice stress analysis tools in a jail setting. NIJ report NCJ 219031. Read the NIJ summary article only. Full report not read.
51. Fuller BF (1984). Reliability and validity of an interval measure of vocal stress. Psychological Medicine 14:159-166. Abstract only.
52. Gamer M, Rill HG, Vossel G, Gödert HW (2006). Psychophysiological and vocal measures in the detection of guilty knowledge. International Journal of Psychophysiology 60:76-87. Abstract only.
53. National Research Council (2003). The Polygraph and Lie Detection. National Academies Press, doi 10.17226/10420. Read in part (executive summary, chapter 6 "Voice Stress Analysis" section).

Cognitive load corpora
54. Schuller B, Steidl S, Batliner A, Epps J, Eyben F, Ringeval F, Marchi E, Zhang Y (2014). The INTERSPEECH 2014 Computational Paralinguistics Challenge: Cognitive and Physical Load. Interspeech 2014, pp. 427-431. Read in part (corpus, baseline, normalisation, conclusion).
55. Van Segbroeck M et al. (2014). Classification of cognitive load from speech using an i-vector framework. Interspeech 2014, pp. 751-755. Read in part (results tables, feature analysis).
56. Huckvale M (2014). UCL system for the Interspeech 2014 cognitive load sub-challenge. Interspeech 2014. Read in part (abstract and introduction). Exact title not checked. UNVERIFIED title.
57. Yap TF, Epps J, Ambikairajah E, Choi EHC (2010). An investigation of formant frequencies for cognitive load classification. Interspeech 2010, pp. 2022-2025. Abstract only (through the ISCA page).
58. Yap TF, Epps J, Ambikairajah E, Choi EHC (2015). Voice source under cognitive load: effects and classification. Speech Communication 72:74-95. Title only. Content UNVERIFIED.

Cues to deception and the confound
59. DePaulo BM, Lindsay JJ, Malone BE, Muhlenbruck L, Charlton K, Cooper H (2003). Cues to deception. Psychological Bulletin 129:74-118. Read in part (Tables 3, 4, 6, 8, 10 and the moderator section).
60. Sporer SL, Schwandt B (2006). Paraverbal indicators of deception: a meta-analytic synthesis. Applied Cognitive Psychology 20:421-446. Abstract only, through a search snippet. Effect sizes UNVERIFIED.
61. Luke TJ (2019). Lessons from Pinocchio: cues to deception may be highly exaggerated. Perspectives on Psychological Science 14:646-671. Abstract only.
62. Bond CF, DePaulo BM (2006). Accuracy of deception judgments. Personality and Social Psychology Review 10:214-234. Abstract only.
63. Streeter LA, Krauss RM, Geller V, Olson C, Apple W (1977). Pitch changes during attempted deception. JPSP 35:345-350. Abstract only.
64. Kirchhübel C, Howard DM (2013). Detecting suspicious behaviour using speech: acoustic correlates of deceptive speech. Applied Ergonomics 44:694-702. Abstract only.
65. Kirchhübel C (2013). The acoustic and temporal characteristics of deceptive speech. PhD thesis, University of York. Abstract read.
66. Vrij A, Mann SA, Fisher RP, Leal S, Milne R, Bull R (2008). Increasing cognitive load to facilitate lie detection: the benefit of recalling an event in reverse order. Law and Human Behavior 32:253-265. Abstract only.
67. Vrij A, Fisher RP, Blank H (2017). A cognitive approach to lie detection: a meta-analysis. Legal and Criminological Psychology 22:1-21. Not read. Figures through a search snippet. UNVERIFIED.
68. Levine TR, Blair JP, Carpenter CJ (2018). A critical look at meta-analytic evidence for the cognitive approach to lie detection. Legal and Criminological Psychology 23:7-19. Not read. Through a search snippet. UNVERIFIED.
69. Blandón-Gitlin I, Fenn E, Masip J, Yoo AH (2014). Cognitive-load approaches to detect deception: searching for cognitive mechanisms. Trends in Cognitive Sciences 18:441-444. Abstract only.
70. Sporer SL (2016). Deception and cognitive load: expanding our horizon with a working memory model. Frontiers in Psychology 7:420. Abstract only.
71. Vrij A, Granhag PA, Porter S (2010). Pitfalls and opportunities in nonverbal and verbal lie detection. Psychological Science in the Public Interest 11:89-121. Title only. Not used for any claim.
72. Ekman P (1985). Telling Lies. Not read. Othello error definition through secondary sources. UNVERIFIED wording.
