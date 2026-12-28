# Behavioural science of lying and truth-telling, for a voice-based method

Date of search: 2026-12-27. Scope: which behaviours, measurable in speech audio and timing, differ between lying and truth-telling, under which interview conditions, and how strong that evidence is. This builds on the earlier note at research/notes/voice-deception.md and checks its open items.

Method: research-hound literature-review stage. Built-in web search first, then reading of primary PDFs (downloaded and text-extracted locally with pdftotext), PubMed and Europe PMC records, Crossref abstract records, and a few pages through Firecrawl. All queries were generic and science-only. Search log at the end.

Source tags used below: "read in full", "read in part (which parts)", "abstract only", "secondary (via X)" when a number comes from another paper that cites it, and UNVERIFIED for anything I could not check. "My arithmetic" marks numbers I computed. "Inference" marks my reading, not a finding of the paper.

---

## 0. Bottom line

1. Across the large cue meta-analysis, most speech and timing cues show no reliable difference between lies and truths. Response latency d = 0.02 (95% CI -0.06 to 0.10, 32 estimates), silent pauses d = 0.01, filled pauses d = 0.00, speech errors d = 0.00, speaking rate d = 0.07 (DePaulo et al. 2003, Tables 3 and 4, read). The median absolute cue effect is d = 0.10 (same paper, p. 96 to 97, read).
2. The vocal cues that do reach significance are small: pitch d = 0.21 (0.08 to 0.34, 12 estimates), vocal tension d = 0.26 (0.13 to 0.39, 10), and impressions of verbal and vocal uncertainty d = 0.30 (0.17 to 0.43, 10) (DePaulo et al. 2003, Tables 4 and 6, read). Luke (2019, preprint read in part) shows the whole cue literature is also consistent with every true effect being zero, because studies averaged about 41 people and power for d = 0.10 was about .06.
3. Conditions matter more than cues. Pitch rises in lies only when senders are motivated (d = 0.59 vs -0.02 without motivation). Latency is longer for unplanned lies and shorter for planned ones. Lies about transgressions show more tension and longer latency (DePaulo et al. 2003, Tables 10 to 13, read).
4. The one timing effect that is large is response time in computerised, speeded, many-trial, within-person tasks: d = 1.049 after bias correction (95% CI 0.930 to 1.169), 114 studies, 3,307 people, about 115 ms on average (Suchotzki et al. 2017, read in part). The same quantity measured in ordinary interviews is d = 0.02. The difference is the paradigm: matched items, many trials per person, instructions to answer fast.
5. The Concealed Information Test (CIT) detects recognition of crime details, not lying as such. Skin conductance d* = 1.55, respiration 1.11, heart rate 0.89, P300 1.89 (Meijer et al. 2014, abstract only). Skin conductance tracks orienting, heart rate and respiration track the effort to suppress arousal while concealing (klein Selle et al. 2016, abstract only).
6. Voice measured inside a CIT or a matched within-person design is almost untested. I found one 2026 study where spoken yes or no answers to a live questioner took about 1.9 to 2.1 s when concealing or faking vs 1.1 s when revealing (Foucher and Huckauf 2026, read in part). I found no CIT study that analysed the acoustics (pitch, intensity, voice quality) of the spoken denials.
7. Best bet for a new method: spoken response onset latency and answer timing in a speeded, matched-question, within-speaker protocol with known ground truth. Second: tempo and fluency under imposed cognitive load. Pitch is the weakest of the three and is better treated as an arousal confound to control for. Details and failure modes are in section 7.

---

## 1. Theories and what each predicts for voice and timing

| Theory | Prediction for voice and timing | Test against meta-analytic data | Held up? |
|---|---|---|---|
| Leakage and emotion (Ekman and Friesen 1969, Ekman 1985) | Detection apprehension gives fear cues: higher pitch, faster and louder speech, pauses, speech errors. Guilt gives lower pitch, softer and slower speech. Cues grow with stakes (as summarised by DePaulo et al. 2003, p. 75, read) | Pitch d = 0.21 overall, d = 0.59 (0.31 to 0.88, 6 estimates) when motivated vs -0.02 when not. Vocal tension d = 0.26. Loudness d = -0.05 (ns). Speech errors 0.00. Silent pauses 0.01 (DePaulo et al. 2003, Tables 4, 6, 10, read) | Partly. Pitch and tension go the predicted way and grow with stakes. Loudness, pauses and errors do not. The classic nurse studies confounded lying with hiding negative affect after an unpleasant film (Scherer et al. 1985, abstract only) |
| Four-factor and cognitive load (Zuckerman et al. 1981, Vrij and colleagues) | Lying is harder, so longer latency, more pauses and hesitations, slower speech, more errors, fewer details | Overall: latency 0.02, silent pauses 0.01, filled pauses 0.00, speaking rate 0.07, details -0.30 (DePaulo et al. 2003, Tables 3 and 4, read). Computerised RT tasks: d = 1.049 (Suchotzki et al. 2017, read in part). Neuroimaging: lying recruits working memory and inhibitory control regions in prefrontal and parietal cortex (Christ et al. 2009, abstract only) | Mixed. The cognitive cost of lying is real in controlled tasks and in the brain. It mostly does not show in free interview speech unless load is imposed (section 3). Deception is not always harder: 13 moderators can remove or reverse the cost (Burgoon 2015, abstract read) |
| Self-presentation (DePaulo 1992, DePaulo et al. 2003) | Liars are less forthcoming, less compelling, more tense, have fewer "ordinary imperfections". Effects should be weak overall and stronger when the lie is identity-relevant or about a transgression | Details -0.30, verbal and vocal immediacy -0.55, uncertainty 0.30, spontaneous corrections -0.29, admitted lack of memory -0.42. Identity-relevant motivation: pitch 0.67, latency 0.36 (ns), silent pauses 0.38 (near significant). Transgression lies: latency 0.27 vs -0.07, tension 0.51 vs 0.09 (DePaulo et al. 2003, Tables 3, 4, 7, 11, 13, read) | Mostly, but with small effects. This framework fits the meta-analysis best, partly because its authors built it alongside that meta-analysis |
| Interpersonal Deception Theory (Buller and Burgoon 1996) | In interaction, liars monitor the listener and repair their behaviour, so they should become more fluent and composed over time | Pitch was higher in interactive than non-interactive studies (d = 0.35, 0.07 to 0.64, 9 estimates, vs -0.06, 3 estimates), which DePaulo et al. call inconsistent with the composure prediction (DePaulo et al. 2003, p. 100, read). In a within-speaker game, liars produced fewer pauses than in their truths, the reverse of what listeners expected (Loy et al. 2018, read in part) | Weakly. The control or strategic part has some support (cue reversals). The composure-over-time prediction failed the one meta-analytic test I found |
| Truth-Default Theory (Levine 2014) | Demeanour, including vocal demeanour, is largely unrelated to honesty. People differ in honest-looking demeanour far more than lies differ from truths. Accuracy improves through content in context and diagnostic questioning, not cue reading (Propositions 11 to 14, read) | Human accuracy 54% (Bond and DePaulo 2006, read in part, earlier note). Lens model: lie judgements are limited mainly by weak cue validity (Hartwig and Bond 2011, read in part). In a training stimulus set, two senders differed by d = 0.41 to 2.72 on cues while truth vs lie differed by d = 0.20 to 0.35, in the wrong direction (Levine et al. 2005 as described in Levine 2018, read in part) | Yes on its negative claims. Its positive claim (expert questioning gives over 90% accuracy, Levine, Clare et al. 2014, as reported in Levine 2014) rests on small expert samples and I did not read that paper (UNVERIFIED in detail) |

Inference for the library: every theory that predicts a vocal effect predicts it conditionally (on stakes, load, planning, transgression or interaction). A method that ignores the conditions is testing the overall average, which is close to zero.

---

## 2. Meta-analytic effect sizes for vocal, paraverbal and timing cues

### 2.1 DePaulo et al. (2003), main estimates

d = mean for lies minus mean for truths, in pooled SD units. N = participants, k = independent estimates. Source: Tables 3, 4 and 6 (read).

| Cue | d | 95% CI | k | N |
|---|---|---|---|---|
| Response latency | 0.02 | -0.06 to 0.10 | 32 | 1,330 |
| Rate of speaking | 0.07 | -0.03 to 0.16 | 23 | 806 |
| Response length | -0.03 | -0.09 to 0.03 | 49 | 1,812 |
| Talking time | -0.35* | -0.54 to -0.16 | 4 | 207 |
| Silent pauses | 0.01 | -0.09 to 0.11 | 15 | 655 |
| Filled pauses | 0.00 | -0.08 to 0.08 | 16 | 805 |
| Mixed pauses | 0.03 | -0.11 to 0.17 | 7 | 280 |
| Non-ah speech disturbances (errors, false starts) | 0.00 | -0.09 to 0.09 | 17 | 750 |
| Word and phrase repetitions | 0.21* | 0.02 to 0.41 | 4 | 100 |
| Pitch (frequency) | 0.21* | 0.08 to 0.34 | 12 | 294 |
| Vocal tension | 0.26* | 0.13 to 0.39 | 10 | 328 |
| Amplitude, loudness | -0.05 | -0.26 to 0.15 | 5 | 177 |
| Verbal and vocal uncertainty (impressions) | 0.30* | 0.17 to 0.43 | 10 | 329 |
| Verbal and vocal involvement | -0.21* | -0.34 to -0.08 | 7 | 384 |
| Verbal and vocal immediacy (impressions) | -0.55* | -0.70 to -0.41 | 7 | 373 |
| Vocal pleasantness | -0.11 | -0.28 to 0.05 | 4 | 325 |

\* p < .05. Most of the vocal "impression" cues are rater judgements, not acoustic measurements. Subjective impressions discriminated more strongly than objective codings of the same cue (DePaulo et al. 2003, Table 14 and p. 101, read). Overall: 158 cues, 1,338 estimates, 120 samples. Median absolute effect across 88 cues = 0.10 (p. 96 to 97, read).

My arithmetic: if two equal-variance normal distributions differ by d, the best possible single-cue AUC is Phi(d / sqrt 2). For d = 0.02 that is 0.506, for d = 0.21 it is 0.559, for d = 0.59 it is 0.662.

### 2.2 Moderators that change voice and timing cues (DePaulo et al. 2003, Tables 10 to 13, read)

- Motivation to succeed: pitch -0.02 (no motivation, k = 6) vs 0.59 (motivated, k = 6), difference significant. Filled pauses 0.09 vs -0.13, non-ah disturbances 0.13 vs -0.10, so motivated liars were slightly more fluent.
- Identity-relevant motivation: pitch 0.67 (0.43 to 0.92, k = 3), response latency 0.36 (-0.11 to 0.84, k = 6, ns), silent pauses 0.38 (-0.01 to 0.77, k = 3).
- Planning (difference unplanned minus planned): response latency 0.20* (0.07 to 0.34, k = 4). Unplanned lies started later than truths, planned lies started relatively sooner. Silent pauses 0.57 (0.00 to 1.14, k = 2).
- Transgression lies vs others: latency 0.27 (-0.02 to 0.55, k = 8) vs -0.07, speaking rate faster 0.32* (0.13 to 0.52, k = 5) vs 0.01, overall tension 0.51* vs 0.09, non-ah disturbances -0.24 vs 0.17 (fewer errors in transgression lies).
- Message duration: longer messages showed larger latency and pitch effects (significant QB for both, k = 8 each).

### 2.3 Sporer and Schwandt (2006), paraverbal cues

- Abstract (read on the publisher page): nine speech behaviours, only two reliable in the sample-size-weighted analysis and four in the unweighted one. Pitch, response latency and speech errors positively related to deception, message duration negatively. Most effects heterogeneous, moderated by content, preparation, motivation, sanctioning, design and operationalisation. Authors caution practitioners. Full text paywalled, not read.
- Per-cue values, secondary only, and the two secondary sources disagree:
  - Levine (2018, Table 1, read) gives absolute d for Sporer and Schwandt (2006, 2007 combined): pitch 0.18*, response latency 0.21*, repetitions 0.17, speech errors 0.08, response length 0.08, filled pauses 0.08, unfilled pauses 0.03, speech rate 0.02.
  - Spence, Villar and Arciuli (2012, introduction, read) say the meta-analysis covered 41 studies and give pitch d = 0.268 and response latency d = 0.177.
  - One citing search summary says Sporer and Schwandt reported effects as r, not d (UNVERIFIED). The weighted vs unweighted analyses may explain the mismatch (inference). No confidence intervals or k per cue reachable. Treat all per-cue numbers here as UNVERIFIED against the primary.

### 2.4 Hartwig and Bond (2011, 2014)

- Lens model (2011, read in part, Table 1 and pp. 650 to 651): 128 documents, 153 sender samples. Cues to perceived deception are much stronger than cues to actual deception. Listeners judge speakers as lying when they sound uncertain (r = .43, k = 10), less vocally immediate (r = -.44, k = 13), pause more (unfilled pauses r = .27, k = 13, ah disturbances r = .22, k = 14), answer later (r = .18, k = 16), speak more slowly (r = -.21, k = 15). Pitch barely drives judgements (r = .07, k = 5, ns). Accuracy decomposes as r_acc = .21 = R_deception x R_perceived x G, with G = .93, R_perceived about .61 to .63 and R_deception about .34 to .36 (the scanned copy shows both .34 and .36). Accuracy is limited mainly by weak valid cues, not by people using the wrong ones. The authors conclude it is easier to improve detection by increasing behavioural differences between liars and truth tellers (the interview approach) than by teaching cues.
- Multiple cues (2014, abstract read via Crossref): 144 samples, 9,380 senders, 26,866 messages, lies predicted from cue combinations "with nearly 70% accuracy", stable across settings. Levine (2018, read in part) reports from it: mean R = .52, median .48, strongest single cue per study r = .43, 96% of studies had R of at least .20, and no theory-specified moderator mattered. Inference: per-study multiple R from many candidate cues is optimistic in-sample, and Levine reads the contrast with per-cue meta-analyses as cue effects being idiosyncratic to sender, message and situation.

### 2.5 Publication bias, power and decline

- Luke (2019, preprint read in part: abstract, power section, simulations, recommendations): DePaulo et al. studies averaged N = 41.18 (median 34). Average power to detect d = 0.10 was .06, the largest study under .11. Of 787 precisely extractable effects, 16.3% were significant, which is too many for that power. Simulated literatures in which every true effect is zero, even without publication bias, resemble the real literature closely. N = 3,142 is needed for .80 power at d = 0.10. Within-subject designs raise power but probably not enough for single labs. Recommends preregistration, open data, many-lab studies.
- Levine (2018, read in part): decline effect, the more often a cue is studied the smaller its pooled effect. Zuckerman et al. (1981) pitch |d| = 2.26 vs DePaulo et al. (2003) 0.21. deTurck and Miller (1985) had latency and pause effects of d = 0.72 to 1.18 that later meta-analyses did not reproduce.

### 2.6 Newer within-speaker primary studies (not meta-analytic)

- Spence, Villar and Arciuli (2012), Italian, 19 adults, one false and one true opinion each, within-subject (read in part: method, results). Pitch 160.88 vs 160.67 Hz, d = 0.006, ns. Response latency median 1,200.77 ms (lie) vs 775.26 ms (truth), Wilcoxon p = .02, r = -0.51. Speech rate 1.95 vs 2.10 words per second, p = .025, d = 0.447.
- Loy, Rohde and Corley (2018), 24 same-sex dyads, 1,149 utterances, speakers chose freely when to lie in a treasure game (read in part: method, speech results). Utterances with a pause were 1.3 times more likely to be true (beta = 0.26, SE = 0.13, p = .04), the opposite of what listeners used. Interpreted by the authors as attempted control.
- Kirchhübel (2013, PhD thesis, York), two within-speaker studies with baseline and deceptive speech, 10 and 37 speakers (read in part: abstract, results summary). For most acoustic parameters, no significant or consistent difference. Temporal measures were more promising but changed direction with interview type and question, and context changed truth tellers' speech in similar ways.
- Foucher and Huckauf (2026), PLOS ONE, 37 recruited, 32 in the spoken phase (read in part: method, latency results). Spoken yes or no answers to a live "mentalist". Response time from end of question to end of answer: reveal 1,112 ms, fake 1,930 ms, conceal 2,134 ms, F(2, 62) = 4.6, p = .01.

---

## 3. Interview methods that make cues larger

| Method | Mechanism | Voice-measurable? | Reported effect | Source and status |
|---|---|---|---|---|
| Reverse-order recall (imposed load) | Extra load hurts liars more | Yes: speech rate, hesitations, errors | Reverse order: liars 142 vs truth tellers 164 words per minute (eta2 = .12), more hesitations (5.96 vs 4.54), more errors (1.91 vs 1.26). Control interviews: none of these differed. Latency and pauses did not differ in either condition. 80 mock suspects, 20 per cell. Police observers: 58% vs 46% overall, lie accuracy 60% vs 42% | Vrij et al. 2008, read in part (Table 1, results, Experiment 2) |
| Reverse order, false intentions | Same | Yes | Reverse order raised the appearance of cognitive load in truth tellers and their misclassification. Liars were not detected better | Fenn et al. 2015, abstract read |
| Cognitive approach overall (load, encourage to say more, unexpected questions) | As above | Partly | 71% vs 56% total accuracy, 14 direct comparisons | Vrij, Fisher and Blank 2017, abstract read via Crossref |
| Re-analysis of the above | | | Advantage "much smaller than previously claimed", control accuracies unusually low, best results from least reliable data | Levine, Blair and Carpenter 2018, abstract read |
| Cognitive approach, human observers | | | 60.00% (56.42 to 63.53), bias-corrected 55.03% (48.83 to 61.16). Naive observers 52.37% (48.80 to 55.93), observers told which cues to use 75.81% (71.52 to 79.86). Publication bias and high heterogeneity | Mac Giolla and Luke 2021, abstract read via Crossref |
| Unexpected questions | Liars prepare for expected questions only | Mostly content (consistency between pairs) | Up to 80% of pairs classified from unanticipated questions, best with drawings | Vrij et al. 2009, abstract read |
| Strategic Use of Evidence (SUE) | Withhold evidence, let the liar contradict it | No, content (statement-evidence inconsistency) | Trained interviewers 85.4% vs untrained 56.1%, 82 trainees, 82 mock suspects | Hartwig et al. 2006, abstract read. Update meta-analysis: guilty suspects give more inconsistencies, late and gradual disclosure beat early disclosure, but small-study effects call for caution (Oleszkiewicz and Watson 2021, abstract read). A d = 1.83 (1.34 to 2.32) attributed to Brimbal and Luke appeared only in a search summary (UNVERIFIED) |
| Verifiability Approach | Liars avoid checkable details | No, content | Verifiable details d = 0.49 (0.25 to 0.74), k = 28. Unverifiable details no difference. Larger for alibis, smaller with credibility incentives | Verschuere, Bogaard and Meijer 2021, abstract read via Crossref. Palena et al. 2021: g = 0.42, k = 20 (search snippet only, UNVERIFIED) |
| Asking for more detail, comparable truth baseline | Truths grow when prompted, lies do not | Content, plus speech duration | Truths more detailed than their own truthful baselines, lies less detailed. Did not raise naive observers' accuracy | Bogaard et al. 2022, abstract read |
| Diagnostic questioning (TDT) | Questions that prompt content checkable against facts | No, content | Experts over 90% when free to question | Levine, Clare et al. 2014 as cited in Levine 2014, read in part (UNVERIFIED against the primary) |

Inference: the paradigms with the largest gains (SUE, verifiability, diagnostic questioning) work on content, not voice. The ones that move voice and timing are load-imposing ones, and their effects are modest, between-subject, and can hurt truth tellers.

---

## 4. The Concealed Information Test

### 4.1 What it detects

A CIT asks about crime details and compares the response to the true detail (probe) with responses to equally plausible wrong alternatives (irrelevants), within the same person. It detects recognition of information, not lying. The NRC (2003, chapter 3, read in part) describes it as eliciting "an orienting response to a specific piece of information that differs from the other items only in the mind of an individual".

Mechanisms by measure:
- Skin conductance reflects orienting. Heart rate deceleration and respiratory suppression reflect arousal inhibition during concealment. 148 students, suspects vs witnesses (klein Selle et al. 2016, abstract only).
- N2, P3, heart rate, skin conductance and blood flow differed for probes whether or not people concealed. Late positive potential and respiration differed only when concealing (Matsuda et al. 2013, abstract only).
- With a 4 s delayed answer, heart rate and respiration differed only in the lie group, skin conductance in both (Ambach et al. 2008, abstract only). With a 27 s delay, respiration and cardiovascular responses differed at both question and answer, skin conductance only at the question (Otsuka et al. 2018, abstract only).

### 4.2 Validity by measure

| Measure | Effect | Source and status |
|---|---|---|
| Skin conductance | d = 1.55 (95% CI 1.41 to 1.69), 169 conditions from 80 lab studies. Mock-crime studies 2.09. Ten studies nearest to optimal conditions 3.12. Higher validity with motivational instructions, deceptive "no" verbal answers, and at least 5 questions | Ben-Shakhar and Elaad 2003, abstract read. CI secondary via Suchotzki et al. 2017 |
| Skin conductance | d* = 1.55 (1.44 to 1.66) | Meijer et al. 2014, abstract read. CI secondary via Suchotzki et al. 2017 |
| Respiration line length | d* = 1.11 | Meijer et al. 2014, abstract only, no CI reached |
| Heart rate | d* = 0.89 | Meijer et al. 2014, abstract only |
| P300 | d* = 1.89. Beat skin conductance only in the personal-item paradigm, not mock crime | Meijer et al. 2014, abstract only |
| Reaction time CIT | d = 1.297 (1.060 to 1.535). Raw probe minus irrelevant difference 49 ms (41 to 57), k = 32 | Suchotzki et al. 2017, read in part |
| All RT deception tasks | d = 1.256 (1.137 to 1.374), bias-corrected 1.049 (0.930 to 1.169), k = 114, n = 3,307. Raw 115 ms. Sheffield Lie Test 180 ms, Differentiation of Deception 106 ms, autobiographical IAT 149 ms. Smaller with motivation to avoid detection (1.110 vs 1.386). Under countermeasures d = 0.128 (-0.172 to 0.429), 17 studies (not found again at the primary source on 2026-12-27, see verified-citations.md) (abstract says n = 348, body text says 384) | Suchotzki et al. 2017, read in part (abstract, results, discussion) |
| CIT vs comparison question polygraph | Median accuracy index A = 0.88 (IQR 0.85 to 0.96) for 13 CIT datasets vs 0.85 (0.83 to 0.90) for 37 CQT datasets, not significantly different | NRC 2003, chapter 5, read in part |

Caveats. Suchotzki et al. note their d is a within-subject standardised paired difference while the physiological meta-analyses mostly use between-group designs, so the numbers are not directly comparable (read). All of these are laboratory studies, mostly mock crimes or personal items.

Why interview latency fails and computerised RT works (Suchotzki et al. 2017, p. 10, read, citing Verschuere, Suchotzki and Debey 2015): meaningful RT needs precise timing, an immediate speeded response, and averaging over about 20 or more trials per condition. Interview studies in DePaulo et al. used stopwatches, natural answers and very few measurements.

### 4.3 Voice or spoken latency in a CIT or matched within-person design

What I found:
- Spoken answers in a CIT-like game with a live questioner: concealment and faking lengthened spoken yes or no response time by about 0.8 to 1.0 s over revealing. Eye measures barely changed in this spoken phase, so the authors call response time "the most reliable indicator of deception in verbal contexts" (Foucher and Huckauf 2026, read in part). The measure is end of question to end of answer, so it mixes onset latency and answer duration. 32 people, one questioner per session, lab card game.
- Ben-Shakhar and Elaad (2003, abstract read): requiring deceptive "no" verbal answers increased skin conductance validity. This is about physiology, not voice, but it shows that saying the denial aloud matters.
- Peak-of-tension test with spoken "no" answers, 44 men: no significant differences in pitch variation, response duration or energy between truthful and deceptive groups. Examiners 79% vs pitch and energy analysis 37% (Cestaro and Dollins, US Department of Defense Polygraph Institute report, about 1994 to 1996, search snippet only, UNVERIFIED, the NCJRS page now redirects).
- Real cases, 75 answers from 3 men, pitch, intensity and duration: prospects "slim" (NCJRS abstract via search snippet only, UNVERIFIED).
- Within-speaker baseline vs deception, acoustic null and context-dependent temporal changes (Kirchhübel 2013, read in part).
- Within-subject single lie vs single truth: latency and speech rate differ, pitch does not (Spence et al. 2012, read in part).
- Within-speaker free-choice lies: pauses go with truth (Loy et al. 2018, read in part).

What I did not find: any CIT that measured fundamental frequency, intensity, voice quality or speech onset latency of the spoken denials across probe and irrelevant items, and any meta-analysis of spoken (voice-key) response latency in deception. Absence in my searches is not proof of absence. Japanese field CIT practice uses spoken answers and might hold such data in police-science journals I could not search.

---

## 5. Within-person baselines in general

Comparison question technique (CQT). The polygraph compares a person's responses to relevant questions with responses to comparison questions, "only for one individual because it is recognized that there are individual differences in basal physiological functioning, physiological reactivity, and physiological response hierarchies ... the absolute magnitude of an individual's physiological response to a relevant question cannot be a valid indicator" (NRC 2003, chapter 3, read in part).

NRC (2003) criticism, read in part (executive summary, chapters 3 and 5):
- "only limited correspondence between the physiological responses measured by the polygraph and the attendant psychological brain states believed to be associated with deception", and responses taken as deception "can have other causes".
- Accuracy varies with examiner, question wording, stigmatised-group membership and examiner expectations. All measured signals can be altered by countermeasures.
- 57 studies, all specific-incident. Laboratory median A = 0.86 (IQR 0.81 to 0.91, 52 datasets, median n = 48). Seven field studies: A from 0.711 to 0.999, median 0.89. The committee believes these overstate field accuracy.
- Screening example at A = 0.90 with 10 spies among 10,000: catching 8 spies flags 1,598 innocent people. Cutting false positives to 39 catches only 2 spies.
- The exact phrase "theoretical rationale ... quite weak" that is often attributed to the NRC was not found in the pages I read (UNVERIFIED wording).

Baselining in interviews:
- Vrij (2016, abstract read): practitioners want within-subject methods, but the popular nonverbal baseline (compare small talk with the critical answer) is flawed because the two are not comparable. Within-subject verbal methods are "a step forward" but give no clear cut-off.
- Comparable truth baseline (Bogaard et al. 2022, abstract read): a truthful statement about a similar event works better as a baseline. Truths exceeded their baselines in detail and lies fell below them.
- Levine (2018), describing Levine et al. (2005): cues varied between messages of the same sender with veracity held constant (d = 0.41 to 0.84 on four of eight cues), and 29 of 32 sender x message x honesty interactions were significant. Inference: a within-speaker baseline helps only if the baseline items are matched to the test items in topic, length, difficulty and emotional load. The CIT does this by design. Free conversation does not.

---

## 6. Verification of section 6 of voice-deception.md

| Item | Status | Evidence |
|---|---|---|
| DePaulo et al. median d = 0.10 (was snippet only) | Holds | "The median effect size is just abs(0.10)", 88 cues (DePaulo et al. 2003, pp. 96 to 97, read). Luke 2019 repeats it |
| Sporer and Schwandt directions and "two of nine" | Holds | Publisher abstract read. Per-cue values remain secondary and inconsistent (section 2.3) |
| Guo et al. cross-domain benchmark numbers (via page summary) | Hold, version changed | Read the PDF of arXiv 2405.06995 v4 (10 June 2026, now marked IEEE Transactions on Affective Computing, adds MDPE as a sixth dataset). Audio-only within-dataset with mel ResNet18: 75.78 (Real-life Trial), 55.69 (Bag-of-Lies), 56.45 (MU3D), 60.06 (DOLOS), plus 52.99 (MDPE). Audio-only single-to-single averages 50.80 to 53.24, wav2vec 52.87. Multi-to-single audio averages 51.15 to 54.36. Best single-to-single fusion average 56.82. New in v4: best multi-to-single fusion 58.88, MM-IDGM 59.02. Folds are subject-independent five-fold. 108 cleaned Real-life Trial clips with 58 subjects confirmed |
| SVC 2025 top accuracy 62.4, F1 43.9 | Holds, with an addition | Table 2 (read): 62.437 accuracy, 43.890 F1, 21 teams. Box of Lies is named as the Stage 1 evaluation set. Box of Lies has 862 lies in 1,049 utterances (82.2%, my arithmetic), so if Table 2 is on that set, the top accuracy is below an always-"lie" baseline (inference, the paper does not say which stage Table 2 reports). Template venue reads "ACM Multimedia '25" |
| NIJ Journal issue 259 vs 260 | Resolved: 260 | NIJ page read: "NIJ Journal Issue 260, July 2008", posted 16 March 2008. LVA flagged 21% and CVSA 8% of deceptive answers. LVA cleared 95% and CVSA 90% of truthful ones (average 91.5%). Overall about 50%. 319 arrestees. 14% vs 40% deceptive. All earlier numbers hold. The novice-expert agreement range (.11 to .52) is not on this page (from the NCJRS abstract, not re-read) |
| DOLOS 3-fold subject independence | Still UNVERIFIED | Searched the DOLOS arXiv text for subject, identity, overlap and fold. The protocol is described only as "a 3-fold split". Not stated |
| Game show behind DOLOS | Confirmed unnamed | Paper says only "a British reality comedy gameshow" |
| Mambreyan et al. 2022 sex-only shortcut | Partly checked, secondary | Karvat Camara et al. 2022 (read in part, Tables 2 to 4) list Mambreyan et al.: linear SVM with IDT features 57.4%, IDT plus gender classifier 64.6%, and report that after their preparation Real-life Trial truth ratio is 35.3% for women vs 78.6% for men. Primary paper unreachable (Cambridge repository returned 503) |
| DecepBench split and erratum | Split: not described. Erratum: now known | No split, fold or subject terms in the paper PDF (read). Erratum (read in full) corrects percentage-point wording, one ablation value (2.3 should be 5.3 points), withdraws an unsupported Bag-of-Lies 80.4% claim and a Deceptive Opinion Spam comparison, and narrows the SHAP colour interpretation. Headline DOLOS metrics unchanged |
| Real-life Trial speaker identity labels | Answered: no ID column | Read the zip central directory and extracted the README and annotation CSV by HTTP range requests (no full download). Files: README, one gesture CSV (columns id, 39 binary gestures, class), clips and transcripts. The README tables give each clip's role and trial name. 41 distinct role and trial strings across 121 clips, vs 56 speakers in the paper, so witness clips from one trial share one string. Speaker IDs must be derived |
| AI Act: is deception inference "intentions"? | Still UNVERIFIED | Commission guidelines (4 February 2025) not read. Law-firm commentary says the guidelines read "emotions or intentions" broadly, and gives call-centre voice monitoring of employee emotions as a prohibited example (search summaries only) |
| CSC licence fee, LDC page | Could not reach | LDC catalog showed "temporarily unavailable while maintenance is being performed" on 2026-12-27 |
| CXD, DSD, DDDM access routes | Not re-checked | Time spent on the behavioural questions instead |

---

## 7. Signals and paradigms most likely to give a voice-measurable, within-speaker difference

Ranked by strength of evidence. None of these is evidence that a voice "lie detector" is possible. They are the places where a real effect is most plausible.

### 7.1 Spoken response onset latency and answer duration in a speeded, matched-item, within-speaker protocol

Design: CIT-style recognition items (one probe among four or five matched alternatives) or an instructed-lie task (Sheffield Lie Test or Differentiation of Deception style), each person answering aloud "yes" or "no" or a one-word answer, at least 20 trials per condition, randomised order, ground truth known, instruction to answer quickly. Measure voice onset relative to question offset from the forced alignment, answer duration, and pre-answer pause, and compare each speaker with their own matched truthful or irrelevant items.

Evidence:
- Strong for the underlying effect with key presses: d = 1.049 bias-corrected, k = 114 (Suchotzki et al. 2017). RT-CIT d = 1.297, 49 ms.
- Weak for the spoken version: one study with 32 people and a mixed latency measure (Foucher and Huckauf 2026), one study with one lie and one truth per person (Spence et al. 2012). No spoken-response meta-analysis found.
- Interview-style latency, without these conditions, is null (d = 0.02, DePaulo et al. 2003).

What would make it fail:
- Countermeasures (d = 0.128 under countermeasures, Suchotzki et al. 2017) and motivation to avoid detection (smaller effects).
- Spoken onset has more measurement noise than a key press. The CIT effect is about 49 ms, so alignment error and voice-onset detection jitter must be well under that (inference). Different first phonemes ("yes" vs "no") have different onset latencies, so the answer word must be balanced across conditions (inference).
- It measures recognition or response conflict, not lying. Innocent people who know the probe (from media or the interview itself) would be flagged. A planned or rehearsed lie can be faster (DePaulo et al. 2003, planning moderator, Table 12).
- Most evidence is instructed lies in the lab with low stakes.
- Base rates (earlier note, section 3.5) and between-person thresholds: a per-speaker comparison removes some person-level variation but gives no universal cut-off (Vrij 2016).

### 7.2 Speech tempo and fluency under imposed cognitive load

Design: within-speaker free recall of an event told forward and then in reverse order, or answers to anticipated and unanticipated questions, with truthful control topics from the same speaker. Measure speech rate, articulation rate, filled and silent pauses, repetitions and self-repairs from the aligned transcript.

Evidence: weak to moderate.
- Vrij et al. (2008): under reverse order, liars spoke about 13% slower (142 vs 164 words per minute, my arithmetic), with more hesitations and errors, none of which appeared in control interviews. Between-subjects, 20 per cell.
- Cognitive approach accuracy for human observers is about 60%, bias-corrected about 55% (Mac Giolla and Luke 2021), and the Vrij et al. (2017) 71% is disputed (Levine et al. 2018).
- Spence et al. (2012): speech rate d = 0.447 within subject.

What would make it fail:
- Load also slows truth tellers and makes them look deceptive (Fenn et al. 2015). Context changes truth tellers' tempo like liars' (Kirchhübel 2013).
- Sign reversals: free-choice liars can be more fluent (Loy et al. 2018), motivated liars produce fewer filled pauses (DePaulo et al. 2003).
- Coaching and preparation remove the difference (Vrij et al. 2008 explain missing latency and pause effects this way).
- Everything known is between-subject or single-message within-subject, so the within-speaker effect size is unknown.

### 7.3 Fundamental frequency (pitch) under motivation and stakes

Evidence: weak. The only vocal cue significant across meta-analyses: d = 0.21 (0.08 to 0.34, k = 12), motivated 0.59 (k = 6), identity-relevant 0.67 (k = 3), interactive 0.35 (k = 9) (DePaulo et al. 2003). Sporer and Schwandt about 0.18 to 0.27 (secondary). But within-subject Italian study null (d = 0.006), acoustic parameters null in two within-speaker studies (Kirchhübel 2013), decline from 2.26 to 0.21 across meta-analyses, and a literature consistent with zero (Luke 2019).

What would make it fail: pitch rises with any arousal, so truthful people who fear disbelief would be flagged, which is exactly the NRC's objection to the polygraph (responses "can have other causes"). Recommended use: record F0 and voice-quality measures (cepstral peak prominence and spectral tilt changed with Stroop load in 16 adults, MacPherson et al. 2017, abstract only) as arousal and load covariates, and pre-register pitch as a secondary outcome only.

### 7.4 What a falsifiable first study could look like (inference)

A consented, ethics-approved recording in which each speaker answers many matched spoken items, some about a mock event they performed and some about matched alternatives, plus a block of instructed lies and truths, with motivation manipulated. Pre-registered primary outcome: within-speaker difference in voice onset latency (probe minus irrelevant, lie minus truth), tested with mixed models and reported as per-speaker AUC with confidence intervals. Required controls: answer-word balance, question-length matching, an "informed innocent" group who know the probe, a countermeasure group, and a second recording site. The existing explainability tool's word alignment gives the onset and duration measures, and its erasure attribution can check that any classifier built on top uses the latency region and not the words or the speaker.

---

## 8. References

Cue meta-analyses and theory
- DePaulo B. M., Lindsay J. J., Malone B. E., Muhlenbruck L., Charlton K., Cooper H. (2003). Cues to deception. Psychological Bulletin 129(1), 74 to 118. DOI 10.1037/0033-2909.129.1.74. PDF at https://smg.media.mit.edu/library/DePauloEtAl.Cues%20to%20Deception.pdf. Read in part (introduction and prior theories, Tables 3, 4, 6, 7, 10 to 13, results text on moderators).
- Sporer S. L., Schwandt B. (2006). Paraverbal indicators of deception: a meta-analytic synthesis. Applied Cognitive Psychology 20(4), 421 to 446. DOI 10.1002/acp.1190. Abstract only (publisher page). Per-cue values secondary via Levine 2018 and Spence et al. 2012.
- Hartwig M., Bond C. F. (2011). Why do lie-catchers fail? A lens model meta-analysis of human lie judgments. Psychological Bulletin 137(4), 643 to 659. DOI 10.1037/a0023589. Scanned copy at https://assets.aclu.org/live/uploads/document/foia/2011-07-Psychological-Bulletin-Why-Do-Lie-Catchers-Fail.pdf. Read in part (abstract, Table 1, lens model section, discussion).
- Hartwig M., Bond C. F. (2014). Lie detection from multiple cues: a meta-analysis. Applied Cognitive Psychology 28(5), 661 to 676. DOI 10.1002/acp.3052. Abstract only (Crossref), details secondary via Levine 2018.
- Luke T. J. (2019). Lessons from Pinocchio: cues to deception may be highly exaggerated. Perspectives on Psychological Science. DOI 10.1177/1745691619838258. Preprint https://osf.io/xt8fq/. Read in part (abstract, power analysis, significance rates, simulations conclusion, recommendations).
- Levine T. R. (2018). Scientific evidence and cue theories in deception research: reconciling findings from meta-analyses and primary experiments. International Journal of Communication 12, 2461 to 2479. https://ijoc.org/index.php/ijoc/article/viewFile/7838/2374. Read in part (meta-analysis tables, decline effect, Hartwig and Bond 2014 summary, explanation section).
- Levine T. R. (2014). Truth-Default Theory (TDT): a theory of human deception and deception detection. Journal of Language and Social Psychology 33(4), 378 to 392. DOI 10.1177/0261927X14535916. Read in part (definitions, modules, Table 3 propositions, conclusion).
- Buller D. B., Burgoon J. K. (1996). Interpersonal deception theory. Communication Theory 6(3), 203 to 242. Not read. Predictions as quoted in DePaulo et al. 2003.
- Burgoon J. K. (2015). When is deceptive message production more effortful than truth-telling? A baker's dozen of moderators. Frontiers in Psychology 6, 1965. DOI 10.3389/fpsyg.2015.01965. Abstract read.
- Ekman P., Friesen W. V. (1969). Nonverbal leakage and clues to deception. Psychiatry 32(1), 88 to 106. Not read. Predictions as summarised in DePaulo et al. 2003.
- Ekman P., O'Sullivan M., Friesen W. V., Scherer K. R. (1991). Face, voice, and body in detecting deceit. Journal of Nonverbal Behavior 15(2), 125 to 135. Not reached (repository copy failed to download). Any classification figure from it is UNVERIFIED.
- Scherer K. R., Feldstein S., Bond R. N., Rosenthal R. (1985). Vocal cues to deception: a comparative channel approach. Journal of Psycholinguistic Research 14(4), 409 to 425. Abstract only.
- Christ S. E., Van Essen D. C., Watson J. M., Brubaker L. E., McDermott K. B. (2009). The contributions of prefrontal cortex and executive control to deception. Cerebral Cortex 19(7), 1557 to 1566. Abstract only.
- MacPherson M. K., Abur D., Stepp C. E. (2017). Acoustic measures of voice and physiologic measures of autonomic arousal during speech as a function of cognitive load. Journal of Voice 31(4), 504.e1 to e9. Abstract only.
- Bond C. F., DePaulo B. M. (2006). Accuracy of deception judgments. Personality and Social Psychology Review 10(3), 214 to 234. Read in part in the earlier note.

Within-speaker speech studies
- Spence K., Villar G., Arciuli J. (2012). Markers of deception in Italian speech. Frontiers in Psychology 3, 453. DOI 10.3389/fpsyg.2012.00453. Read in part (introduction, method, results) via Europe PMC.
- Loy J. E., Rohde H., Corley M. (2018). Cues to lying may be deceptive: speaker and listener behaviour in an interactive game of deception. Journal of Cognition 1(1), 42. DOI 10.5334/joc.46. Read in part (abstract, participants, coding, speech results).
- Kirchhübel C. (2013). The acoustic and temporal characteristics of deceptive speech. PhD thesis, University of York. https://etheses.whiterose.ac.uk/4790/. Read in part (abstract, summary of temporal findings, sections 7 to 8 excerpts).
- Foucher V., Huckauf A. (2026). Effects of deception on pupils, blinks, fixations, and response times in a social interactive concealed information test. PLOS ONE 21(11), e0361498. Read in part (abstract, design, response latency results, limitations) via Europe PMC.

Interview methods
- Vrij A., Mann S., Fisher R. P., Leal S., Milne R., Bull R. (2008). Increasing cognitive load to facilitate lie detection: the benefit of recalling an event in reverse order. Law and Human Behavior 32(3), 253 to 265. Read in part (Table 1, results, Experiment 2 accuracy).
- Fenn E., McGuire M., Langben S., Blandón-Gitlin I. (2015). A reverse order interview does not aid deception detection regarding intentions. Frontiers in Psychology 6, 1298. Abstract read.
- Vrij A., Fisher R. P., Blank H. (2017). A cognitive approach to lie detection: a meta-analysis. Legal and Criminological Psychology 22(1), 1 to 21. Abstract read (Crossref).
- Levine T. R., Blair J. P., Carpenter C. J. (2018). A critical look at meta-analytic evidence for the cognitive approach to lie detection. Legal and Criminological Psychology 23(1), 7 to 19. Abstract read (Crossref).
- Mac Giolla E., Luke T. J. (2021). Does the cognitive approach to lie detection improve the accuracy of human observers? Applied Cognitive Psychology 35(2), 385 to 392. DOI 10.1002/acp.3777. Abstract read (Crossref).
- Vrij A., Leal S., Granhag P. A., Mann S., Fisher R. P., Hillman J., Sperry K. (2009). Outsmarting the liars: the benefit of asking unanticipated questions. Law and Human Behavior 33(2), 159 to 166. Abstract read.
- Hartwig M., Granhag P. A., Strömwall L. A., Kronkvist O. (2006). Strategic use of evidence during police interviews: when training to detect deception works. Law and Human Behavior 30(5), 603 to 619. Abstract read.
- Oleszkiewicz S., Watson S. J. (2021). A meta-analytic review of the timing for disclosing evidence when interviewing suspects. Applied Cognitive Psychology 35(2), 342 to 359. Abstract read (Crossref).
- Verschuere B., Bogaard G., Meijer E. (2021). Discriminating deceptive from truthful statements using the verifiability approach: a meta-analysis. Applied Cognitive Psychology 35(2), 374 to 384. Abstract read (Crossref).
- Palena N., Caso L., Vrij A., Nahari G. (2021). The verifiability approach: a meta-analysis. Journal of Applied Research in Memory and Cognition 10(1), 155 to 166. Snippet only (numbers UNVERIFIED).
- Vrij A. (2016). Baselining as a lie detection method. Applied Cognitive Psychology 30(6), 1112 to 1119. Abstract read (Crossref).
- Bogaard G., Nußbaum J., Schlaudt C., Meijer E. H., Nahari G., Vrij A. (2022). A comparable truth baseline improves truth/lie discrimination. Applied Cognitive Psychology 36(5), 1060 to 1071. Abstract read (Crossref).
- Levine T. R., Clare D. D., Blair J. P., McCornack S., Morrison K., Park H. S. (2014). Expertise in deception detection involves actively prompting diagnostic information rather than passive behavioral observation. Human Communication Research 40(4), 442 to 462. Not read, result as cited in Levine 2014.
- Blair J. P., Levine T. R., Shaw A. J. (2010). Content in context improves deception detection accuracy. Human Communication Research 36(3), 423 to 442. Not read.

Concealed Information Test and reaction time
- Ben-Shakhar G., Elaad E. (2003). The validity of psychophysiological detection of information with the Guilty Knowledge Test: a meta-analytic review. Journal of Applied Psychology 88(1), 131 to 151. Abstract read (PubMed). CI secondary via Suchotzki et al. 2017.
- Meijer E. H., klein Selle N., Elber L., Ben-Shakhar G. (2014). Memory detection with the Concealed Information Test: a meta analysis of skin conductance, respiration, heart rate, and P300 data. Psychophysiology 51(9), 879 to 904. Abstract read (PubMed).
- Suchotzki K., Verschuere B., Van Bockstaele B., Ben-Shakhar G., Crombez G. (2017). Lying takes time: a meta-analysis on reaction time measures of deception. Psychological Bulletin 143(4), 428 to 453. Accepted manuscript https://biblio.ugent.be/publication/8512398/file/8512399.pdf. Read in part (abstract, introduction on interview RTs, overall and moderator results, countermeasures, discussion).
- klein Selle N., Verschuere B., Kindt M., Meijer E., Ben-Shakhar G. (2016). Orienting versus inhibition in the Concealed Information Test. Psychophysiology 53(4), 579 to 590. Abstract read.
- Matsuda I., Nittono H., Ogawa T. (2013). Identifying concealment-related responses in the concealed information test. Psychophysiology 50(7), 617 to 626. Abstract read.
- Ambach W., Stark R., Peper M., Vaitl D. (2008). Separating deceptive and orienting components in a Concealed Information Test. International Journal of Psychophysiology 70(2), 95 to 104. Abstract read.
- Otsuka T., Mizutani M., Yagi A., Katayama J. (2018). The act of answering questions elicited differentiated responses in a Concealed Information Test. Journal of Forensic Sciences 63(6), 1769 to 1775. Abstract read.
- Cestaro V. L., Dollins A. B. (about 1994 to 1996). An analysis of voice responses for the detection of deception. US Department of Defense Polygraph Institute report. Search snippet only, UNVERIFIED (title, year and numbers).

Polygraph review
- National Research Council (2003). The Polygraph and Lie Detection. National Academies Press. DOI 10.17226/10420. https://www.nationalacademies.org/read/10420. Read in part (executive summary, chapter 3 conclusions and theory section, chapter 5 quantitative assessment).

Items from the earlier note checked here
- Guo X. et al. (2024, v4 10 June 2026). Benchmarking cross-domain audio-visual deception detection. arXiv 2405.06995 (IEEE Transactions on Affective Computing per the PDF header). Read in part (abstract, Tables 2 to 4, fusion summary).
- Guo X. et al. (2023). Audio-visual deception detection: DOLOS dataset and parameter-efficient crossmodal learning. arXiv 2303.12745. Read in part (dataset, protocols).
- Lin X., Guo X. et al. (2025). SVC 2025: the first multimodal deception detection challenge. arXiv 2508.04129. Read in part (datasets, metrics, Table 2).
- Braverman E. et al. (2025). DecepBench. SICon 2025, pp. 50 to 64. Paper PDF searched for split terms, erratum (https://aclanthology.org/2025.sicon-1.3e1.pdf) read in full.
- Karvat Camara M. et al. (2022). Can lies be faked? arXiv 2211.13035. Read in part (Tables 2 to 4).
- Mambreyan A., Punskaya E., Gunes H. (2022). Dataset bias in deception detection. ICPR 2022. Not reached, numbers secondary via Karvat Camara et al.
- Damphousse K. R. (2008). Voice stress analysis: only 15 percent of lies about drug use detected in field test. NIJ Journal 260. https://nij.ojp.gov/topics/articles/voice-stress-analysis-only-15-percent-lies-about-drug-use-detected-field-test. Read in full (main text).
- Pérez-Rosas V. et al. (2016). Real-life Trial Deception Detection Dataset, version 1.0, README and annotation CSV inside the distributed zip. Read in part (structure and clip tables) via HTTP range requests.

---

## Appendix: search log (2026-12-27)

Built-in web search unless noted.
1. DePaulo et al. 2003 cues to deception PDF
2. Luke 2019 Pinocchio preprint
3. Sporer and Schwandt 2006 paraverbal effect sizes (twice, plus one Firecrawl search for a PDF)
4. Hartwig and Bond 2011 lens model
5. Vrij, Fisher and Blank 2017 cognitive approach meta-analysis
6. Mac Giolla and Luke 2021 cognitive approach and observers
7. Meijer et al. 2014 CIT meta-analysis
8. CIT with vocal responses, speech onset latency, fundamental frequency
9. Walczyk response time, activation-decision-construction model
10. Voice key and lying response latency
11. Guilty knowledge test voice pitch acoustic analysis
12. Firecrawl research paper search: concealed information test vocal response voice acoustic speech latency
13. Sheffield Lie Test original paper, response times
14. NRC 2003 accuracy index and comparison question theory (twice)
15. Reverse order recall cues and accuracy
16. SUE meta-analysis 2014 and timing of evidence disclosure
17. Verifiability approach meta-analyses
18. Truth-Default Theory PDF and propositions
19. Strategic questioning and expert accuracy
20. Recent meta-analyses of paraverbal cues (2019 to 2024)
21. Ekman et al. 1991 face, voice and body
22. Dataset bias in deception detection (ICPR 2022)
23. DecepBench erratum
24. Commission guidelines on Article 5(1)(f), emotions or intentions
Direct lookups by DOI or PMID: Semantic Scholar API, Crossref API, PubMed E-utilities, Europe PMC full text. Direct page reads: NIJ article, NAP chapters (via Firecrawl), arXiv PDFs, ACL Anthology PDFs, the Real-life Trial zip directory, README and CSV (byte ranges only).
