# Deception detection from the voice: literature check

Date of search: 2026-12-27. Scope: the voice part only (speech audio, its transcript, and audio-visual work where the audio result is reported). The language-model part is out of scope here.

Method: research-hound literature-review stage. Built-in web search first, then reading of the papers and pages that search pointed to (web fetch, plus local text extraction of PDFs). Firecrawl was used twice, only to locate one access page and one quotation. No personal names, project names or machine paths were put in any query. A search log is at the end.

How to read the source tags: every reference in section 7 is marked "read in full", "read in part (which parts)" or "abstract or snippet only". Numbers that came to me through an automated page summary, not from text I extracted and read myself, are marked "(via page summary)". Anything I could not check is marked UNVERIFIED.

---

## 0. Bottom line

1. The science does not support a voice lie detector. Machine results on speech are modest inside one dataset (roughly 60 to 75 percent accuracy or UAR, against chance levels of 50 to 60 percent) and drop to about chance across datasets. The clearest audio-only cross-dataset numbers average 51 to 54 percent accuracy (Guo et al. 2024/2025 benchmark, via page summary). In the largest game-show set, DOLOS, the audio-only model has an AUROC of 52.5 percent (Guo et al. 2023, Table 2, read).
2. Humans are near chance too: 54 percent overall and 53 percent for audio-only material (Bond and DePaulo 2006, Table 2, read). Commercial voice stress analysers performed at chance in independent laboratory and field tests (Hollien et al. 2008, Harnsberger et al. 2009, Damphousse et al. 2007).
3. A large share of reported machine performance can be explained by words, speaker identity, and the way each dataset was built, not by anything in the voice. Examples below include a mock-crime corpus where the label is tied to the question phase, a courtroom set with speaker overlap across folds and truthful clips from a different video source, and a game-show set where one host speaks more than half the utterances.
4. Law: in the EU, emotion recognition is prohibited in workplaces and schools (AI Act Article 5(1)(f)) and is high-risk elsewhere (Annex III point 1(c)). Polygraphs "or similar tools" are high-risk for law enforcement (Annex III 6(b)) and for migration and border authorities (Annex III 7(a)). The Annex III obligations now apply from 2 December 2027 after the 2026 Digital Omnibus amendment. In the US, the Employee Polygraph Protection Act names "voice stress analyzer" in its definition of a lie detector.
5. The defensible and, as far as I could find, new contribution is an audit, not a detector: use erasure attribution to measure, per word and per audio region, whether a deception classifier's output rests on the voice, on the words, or on shortcuts such as speaker identity and recording channel, with built-in positive controls that prove the audit can see each of these. I found no prior work that does this for speech deception (section 5).

---

## 1. State of the art in automatic deception detection from speech

### 1.1 Results table

Accuracy is against the stated chance level. "Speaker-independent" means no speaker appears in both training and test. Where a paper does not say, I write "not stated".

| Study | Data | Features and model | Protocol | Reported result | Source status |
|---|---|---|---|---|---|
| Hirschberg et al. 2005, Interspeech | CSC corpus, 32 speakers, 9,491 sentence-like units with local truth or lie labels | About 150 prosodic features (pitch, energy, duration), lexical features (LIWC, cue words, filled pauses), speaker-dependent ratios, Ripper rule learner | Five random 90/10 splits. Not speaker-independent. Subject ID was itself a feature | Majority baseline error 39.8 percent. Acoustic only 38.5, lexical only 39.0, both 37.2, plus speaker-dependent features 33.6 percent error (66.4 percent accuracy) | read in full |
| Graciarena et al. 2006, ICASSP | CSC | Prosodic SVM, prosodic plus lexical SVM, cepstral GMM, score fusion | Per-speaker 90/10 split. The paper states the experiments are speaker-dependent | Chance 60.4. Acoustic GMM 62.1, prosodic 62.7, prosodic plus lexical 62.9, best fusion 64.4 percent | read in part (setup, Table 1) |
| Schuller et al. 2016, ComParE challenge baseline | Deceptive Speech Database (DSD), 72 speakers, 1,556 instances | 6,373 openSMILE ComParE functionals, linear SVM | Fixed train, development, test split. Speaker disjointness not stated for this sub-challenge (it is stated for the sincerity one) | UAR 61.9 dev (the text says 61.1, Table 3 says 61.9), 68.3 test | read in part (deception sections, baselines, Table 3) |
| Montacié and Caraty 2016, Interspeech | DSD | Pause and phone-duration prosody from ASR, plus "answer type" bag-of-words (affirmation, negation, offence denial, opinion and so on) | Challenge split | Best test UAR 72.1 (dev 74.9 with answer-type features) | read in part (data, systems, results) |
| Levitan et al. 2016, Interspeech | DSD, plus a cross-corpus test | openSMILE, DAL and LIWC lexical, phonotactic, SMO and ensembles | Challenge split, and train on a Columbia deception corpus then test on DSD dev | Best test UAR 69.4. Cross-corpus: lexical 47.4 to 49.7 UAR (at or below chance), acoustic 59.8 UAR (vs 60.7 within DSD) | read in part (results tables, discussion) |
| Mendels et al. 2017, Interspeech | CXD subset, 37,870 balanced inter-pausal units | Trigrams (LR), openSMILE IS09 and IS13 (RF, DNN), MFCC BLSTM, word-embedding BLSTM, joint hybrid | Random 76/4/20 split of units. Speaker split not stated | F1: trigrams 61.2, IS09 DNN 62.7, MFCC BLSTM 54.6, hybrid 63.9 (chance 50) | read in full (excluding references) |
| Levitan et al. 2018, Interspeech | CXD, 7,878 balanced question segments | 384 openSMILE IS09 features, random forest | Random 80/20 split. Speaker split not stated | F1 72.3 (accuracy 74.7). With gender and native language 72.8. Human interviewers 56.75 percent | read in full (excluding references) |
| Pérez-Rosas et al. 2015, ICMI | Real-life Trial, 121 clips | Unigrams and bigrams from transcripts, manually annotated gestures. No acoustic features | Leave-one-clip-out. 56 speakers, so speakers repeat across folds | 75.2 percent with all features (decision tree), chance 50.4. Humans on audio only 51.2 to 59.5 percent | read in part (dataset, experiments, human study) |
| Soldner et al. 2019, NAACL | Box of Lies, 1,049 utterances | Linguistic, facial, dialogue features, random forest. No acoustic features | Five-fold CV. The host is in 553 of 1,048 utterances | Up to 69 percent. Players' own in-game guesses 56 percent. Language was the best single modality | read in part (data, human baseline, setup) |
| Guo et al. 2023, ICCV (DOLOS) | DOLOS, 1,675 clips, 213 people | wav2vec 2.0 audio branch, ViT visual branch, adapters and fusion | 3-fold train-test protocol. Subject independence not stated in what I read | Audio only: accuracy 59.2, F1 73.5, AUROC 52.5. Best fusion: accuracy 66.8, AUROC 64.6. Cross-testing audio-only, trained on DOLOS: 55.4 on Bag-of-Lies, 59.2 on Real-life Trial | read in part (dataset, protocols, Tables 2 to 4) |
| Luna-Jiménez et al. 2022, IberSPEECH | Bag-of-Lies audio | eGeMAPS vs xlsr-wav2vec 2.0 and other embeddings, SVM | Subject-wise 3-fold CV | Best turn-level test accuracy 68.1 (plus or minus 5.1), but the same configuration's validation accuracy was 47.3 | read in part (method, Table 1) |
| Guo et al. 2024/2025, arXiv benchmark | Real-life Trial, Bag-of-Lies, MU3D, Box of Lies, DOLOS | Mel-spectrogram ResNet, openSMILE MLP, wav2vec, visual models, fusion | Subject-independent 5-fold within a dataset, and cross-dataset | Audio only within a dataset: 75.8 (Real-life Trial), 55.7 (Bag-of-Lies), 56.5 (MU3D), 60.1 (DOLOS). Audio only across datasets: average 50.8 to 53.2. Best fusion across datasets: 56.8 | read in part (via page summary of the HTML, Tables II to V) |
| Braverman et al. 2025, SICon (DecepBench) | DOLOS plus Whisper transcripts | BERT text, HuBERT audio, SlowFast video, ImageBind fusion, SHAP and LIME | Split not described in what I read. An erratum exists | Text 66.8, audio (HuBERT) 71.2, fusion 85.3 accuracy | read in part (methods, results, Tables 1 to 3) |
| SVC 2025 challenge, arXiv | Train on Real-life Trial, Bag-of-Lies, MU3D. Test set not described in the page I read | Audio-visual, 21 teams | Cross-domain | Top accuracy 62.4, top-team F1 43.9 | read in part (via page summary) |
| Chou, Liu and Lee 2021, APSIPA Transactions | DDDM, Mandarin dialogue game, 27.2 h, 96 speakers | Speech and language descriptors, dialogue dynamics | not checked | 80.61 percent UAR | abstract or snippet only |

### 1.2 What the table says, by feature family

Acoustic and prosodic hand-crafted features. Pitch maximum and intensity maximum were higher in lies across all CXD speakers, but the effect varied by gender and native language (Levitan et al. 2018, Tables 1 and 2). Within one corpus these features give a few points to about 20 points over chance. In the oldest careful study they were barely above the majority baseline (Hirschberg et al. 2005).

Lexical features. Words are at least as strong as voice inside a corpus: trigrams F1 61.2 vs acoustic 59.5 to 62.7 on CXD (Mendels et al. 2017), and language was the best single modality in Box of Lies (Soldner et al. 2019). Words travel badly across corpora: lexical models fell to 47 to 50 percent UAR when moved from one Columbia corpus to DSD, while openSMILE acoustic features held at 59.8 (Levitan et al. 2016). A 2026 meta-analysis of text-only (verbal) deception models finds a pooled accuracy of 74.4 percent and argues for a ceiling of 70 to 75 percent, with only 23.96 percent of models tested on independent data (Loconte et al. 2026, abstract only).

Self-supervised speech embeddings. wav2vec 2.0 is the most used encoder. In DOLOS the wav2vec audio branch reached AUROC 52.5 (Guo et al. 2023). In the cross-dataset benchmark wav2vec averaged 52.9 percent single-to-single (via page summary). One HuBERT result of 71.2 percent on DOLOS comes from a paper whose split I could not find and which has an erratum (Braverman et al. 2025). I found no peer-reviewed deception study using WavLM, and none using the Whisper encoder as the acoustic representation. Whisper appears only as a transcription front end (DecepBench). Absence in my searches is not proof of absence.

Multimodal. Fusion adds a few points inside a dataset (DOLOS 59.2 audio to 66.8 fused) and almost nothing across datasets (best cross-domain fusion 56.8, via page summary). The 2026 multimodal language model papers (DeceptionX, ThinkDeception) report state-of-the-art results and produce reasoning text. Their abstracts give no numbers and do not say whether the reasoning was tested for faithfulness (abstract only).

---

## 2. Datasets

### 2.1 Summary

| Dataset | Size | Language | How lies were elicited | Stakes and sanction | Licence and access |
|---|---|---|---|---|---|
| CSC (Columbia-SRI-Colorado), LDC2013S09 | 32 speakers. 15.2 h of dialogue, about 7 h of subject speech (Hirschberg et al. 2005). LDC announcement says 32 h of audio | American English | Subjects told they could win a 100 dollar prize if they convinced an interviewer they matched a "top entrepreneur" profile. They lied about 4 of 6 task areas and marked each answer true or false with hidden pedals | Sanctioned (instructed). Low to moderate stakes, money and self-presentation | LDC licence, open to members and non-members, fee not confirmed (UNVERIFIED). Not free |
| CXD (Columbia cross-cultural) | Project page: 134 conversations, 268 subjects. Later papers: 170 conversations, 340 subjects, over 120 h | English spoken by native American English and native Mandarin speakers | Fake-resume game. Each subject wrote false answers to a random half of 24 biographical questions. Key-press labels per phrase | Sanctioned. 1 dollar gained or lost per judgement | No access route on the project pages I read. UNVERIFIED, probably on request to the authors |
| DSD (ComParE 2016 Deception) | 72 speakers, about 162 min, 1,556 instances, 432 D vs 1,123 ND in the challenge table | English | Mock theft of an exam key under a false identity, then an interview by an embodied conversational agent. Guilty participants lied about the theft. Everyone answered ten background questions truthfully first | Sanctioned, low stakes | Distributed to challenge participants. Current access route not found (UNVERIFIED) |
| Real-life Trial (Pérez-Rosas et al. 2015) | 121 clips, 61 deceptive and 60 truthful, 56 speakers, mean 28 s (about 56 min in total, my arithmetic) | American English | Public trial videos. Defendant testimony with a guilty verdict labelled deceptive, testimony supporting acquitted people labelled truthful, exoneree testimony from the Innocence Project website labelled truthful | Unsanctioned, high stakes. Labels from verdicts are noisy | Direct zip download, no sign-in. On 2026-12-27 the link returned HTTP 200 and a 248,760,721-byte zip. The download page states GPL for all downloads. The clips show real, identifiable people |
| Bag-of-Lies (Gupta et al. 2019) | 35 subjects, 325 recordings (162 lies, 163 truths), EEG for 22 subjects | Not stated in what I read. One paper lists all subjects as Indian | Subjects described 6 to 10 images and chose to describe each truthfully or falsely. Smartphone video and audio | Sanctioned, low stakes | 6.14 GB archive on Google Drive, password sent only after a licence agreement signed by the head of the institution or registrar. Research and education only |
| Box of Lies (Soldner et al. 2019) | 25 videos, 26 people, 1,049 utterances, 862 lies vs 187 truths | American English | Talk-show game. One player describes an object, truthfully or not, and the other guesses | Sanctioned, low stakes, entertainment. Host is in 553 utterances | Annotation zip (409,677 bytes, checked 2026-12-27) downloadable without sign-in under the page-wide GPL. The audio and video are not included and come from broadcaster-owned YouTube uploads |
| MU3D (Lloyd et al. 2019) | 80 speakers (20 each of Black women, Black men, White women, White men), 320 videos | American English | Each speaker told a truth and a lie, each positive and negative, about people in their social life | Sanctioned, low stakes | Password-protected zip after a signed usage agreement emailed to the curator. CC BY-NC-ND 3.0 US. Free for academic research |
| DOLOS (Guo et al. 2023) | 1,675 clips, 213 people (141 male, 72 female), 84 episodes, 2 to 19 s clips | English (a "British reality comedy gameshow" on YouTube, show not named in the paper) | Players read a card statement about their own life, true or false, and defend it under questioning | Sanctioned, low stakes, celebrities ("public personalities") | Account required, terms and release agreement, academic use only, institutional email and a faculty supervisor required. "Independent or personal projects" do not qualify. Videos fetched from YouTube links the lab does not own |
| MDPE (Cai et al. 2024) | 193 subjects, over 104 h | Chinese | Interview-based deception plus personality and emotion data | Not checked | Signed EULA emailed for a passcode. CC BY-NC-SA 4.0 (Hugging Face card) |
| DDDM (Huang et al. 2019) | 96 speakers, 27.2 h | Mandarin (Taiwan) | Dyadic dialogue game about daily-life topics | Sanctioned, low stakes | Access route not found (UNVERIFIED) |
| T4-Deception (2026 preprint) | 1,695 samples, 4 countries | Multiple | "To Tell The Truth" television format | Sanctioned, low stakes | Release announced as future. Availability UNVERIFIED |

### 2.2 Which can be downloaded without a sign-in, form or accepted terms

- Can: Real-life Trial (audio-visual clips and transcripts in one zip). It still carries the GPL notice on the page, which is an odd licence for data and does not settle rights in the court footage or the privacy of the people shown. Treat it as research use only and do not redistribute clips.
- Partly: Box of Lies annotations only. There is no audio in the download.
- Cannot: CSC (LDC licence and fee), Bag-of-Lies (institution-signed licence), MU3D (signed usage agreement), DOLOS (account, terms, supervisor), MDPE (EULA). CXD, DSD and DDDM have no public route that I could find.

Practical consequence: the only speech deception data an independent maintainer can use today without paperwork is Real-life Trial, which has 121 clips. A 95 percent confidence interval on 60 percent accuracy with 121 clips is about plus or minus 8.7 points (my arithmetic: 1.96 times the square root of 0.6 times 0.4 over 121). Any study on it alone is small.

---

## 3. Validity

### 3.1 Humans

- Meta-analysis of 206 documents and 24,483 judges: 54 percent correct, 47 percent of lies and 61 percent of truths classified correctly (Bond and DePaulo 2006, abstract, read).
- By medium, between studies: video only 50.5 percent, audio only 53.0 percent, audiovisual 54.0 percent correct (Table 2, read). Lies are more detectable when they can be heard than when only seen.
- Experts were not reliably more accurate than lay judges (Bond and DePaulo 2006, read in part).
- Dataset-level human baselines agree: 56.75 percent on CXD (Levitan et al. 2018), 51 to 60 percent on Real-life Trial audio (Pérez-Rosas et al. 2015), 56 percent for Box of Lies players (Soldner et al. 2019).

### 3.2 Cues

- 158 cues across 1,338 estimates (DePaulo et al. 2003, abstract only). A citing source gives a median effect of d = 0.10 (snippet only, UNVERIFIED).
- Paraverbal cues: pitch, response latency and speech errors rise and message duration falls in lies. Only two of nine cues were reliable in the sample-size-weighted analysis, effects were small and heterogeneous, and the authors warn practitioners against relying on them (Sporer and Schwandt 2006, abstract only).
- Linguistic cues: small overall effects, moderated by event type, motivation and other factors (Hauch et al. 2015, abstract only).
- Published cue effects may be inflated by small samples and poor practices (Luke 2019, abstract only).

### 3.3 Commercial voice stress analysis

- National Research Council (2003): research and the few controlled tests "offer little or no scientific basis for the use of the computer voice stress analyzer or similar voice measurement instruments as an alternative to the polygraph" (excerpt of the chapter text, read in part).
- NIJ-funded jail field study (Damphousse et al. 2007, NCJ 219031): 319 arrestees, answers checked against urine tests. LVA flagged 21 percent and CVSA 8 percent of deceptive answers, and cleared 95 and 90 percent of truthful ones. Overall accuracy about 50 percent. Novice-expert agreement correlations 0.11 to 0.52. Arrestees lied less when they believed the device worked (14 percent vs 40 percent in a comparison survey) (NIJ Journal article and NCJRS abstract, read). The NIJ Journal issue number is 259 by the legacy URL, a page summary said 260 (UNVERIFIED).
- CVSA laboratory and field test, 48 adults, double-blind: hit rates about 50 to 65 percent, false positives as high or higher, about chance (Hollien et al. 2008, abstract only).
- LVA, 24 men and 24 women, double-blind with manufacturer-trained examiners: hit rates 42 to 56 percent, false positives 40 to 65 percent, about chance (Harnsberger et al. 2009, abstract only).
- Eriksson and Lacerda (2007) found no scientific basis for VSA or LVA claims. The publisher withdrew the online article after legal threats from a vendor (secondary sources only, UNVERIFIED in detail).

### 3.4 How much of the machine performance comes from words, speakers or dataset design

Words. Lexical features match or beat acoustic ones within corpora (Mendels et al. 2017, Soldner et al. 2019). On DSD the best entry used answer-type keyword features (offence denial, negation and so on) to reach 72.1 test UAR (Montacié and Caraty 2016). Self-supervised speech encoders also encode phonetic and lexical content, so an "audio-only" model is not evidence that the voice carries the signal (this is an inference, and section 5 proposes a test for it).

Dataset design confounds, three concrete cases.
- DSD: all background answers are labelled non-deceptive, and the deceptive class only occurs in the theft phase from guilty participants (Schuller et al. 2016, read). A model can therefore score above chance by recognising the interview phase or the question topic. This is my inference from the design, and it fits the strong answer-type results above.
- Real-life Trial: speakers repeat across leave-one-clip-out folds (56 speakers, 121 clips), and truthful exoneree clips come from a different website (Pérez-Rosas et al. 2015, read). Channel and source differences are a plausible shortcut (my inference). A classifier that only predicts the speaker's sex reportedly explains published results on this set (Mambreyan et al. 2022, snippet only, UNVERIFIED in detail). Audio-only accuracy on this set is 75.8 percent within the set but about chance across sets (Guo et al. benchmark, via page summary).
- Box of Lies: 82 percent of utterances are lies and one host speaks 553 of 1,048 utterances (Soldner et al. 2019, read).

Speaker dependence. Hirschberg et al. (2005) got their biggest gain by adding speaker-dependent features including subject ID. Graciarena et al. (2006) state that their split is speaker-dependent. Several later papers do not state their split. In a neighbouring task, depression from speech, a controlled 2026 study found that speaker overlap "significantly boosts performance" and accuracy "drops sharply on unseen speakers" (Yeh et al. 2026, abstract only).

Metric choice. On DOLOS the audio-only model has F1 73.5 but AUROC 52.5 (Guo et al. 2023, read). High F1 with chance-level AUROC is the pattern of a model that mostly predicts the majority "deceptive" class (899 of 1,675 clips). That reading is my inference. Report AUROC and UAR, not F1 alone.

Unstable small-sample results. On Bag-of-Lies the best wav2vec configuration had 68.1 percent test accuracy but 47.3 percent validation accuracy (Luna-Jiménez et al. 2022, Table 1, read).

### 3.5 Base rates

In real use most statements are true, so even a decent classifier produces mostly false alarms. My arithmetic, with sensitivity and specificity both 70 percent:
- If 10 percent of statements are lies, then out of 1,000 statements 70 lies and 270 truths are flagged. Only 21 percent of flagged statements are lies.
- If 1 percent are lies, only 2.3 percent of flagged statements are lies.
- At 60 percent sensitivity and specificity and 10 percent lies, 14 percent of flags are lies.
The NIJ field study shows the other failure mode: high specificity, very low sensitivity (8 to 21 percent).

### 3.6 Cross-dataset generalisation

- Audio only, single source to single target: averages 50.8 to 53.2 percent. Multi-source: 51.2 to 54.4 percent. Best fusion: 56.8 percent (Guo et al. benchmark, via page summary).
- DOLOS-trained audio model on other sets: 55.4 and 59.2 percent (Guo et al. 2023, Table 3, read).
- Cross-domain challenge: best accuracy 62.4 percent with F1 43.9 (SVC 2025, via page summary).
- Lexical models fell below chance across corpora, acoustic ones held at 59.8 UAR (Levitan et al. 2016, read). This is the one positive cross-corpus acoustic result I found. It is a single pair of corpora and the target, DSD, has the phase confound described above.
- A text-only model trained on low-stakes lies did better on high-stakes lies than on low-stakes ones (Karvat Camara et al. 2022, abstract only). This is odd and suggests dataset artefacts.

Fair summary: within a dataset, voice features carry a small, real-looking signal in some corpora. Nothing I found shows a vocal deception signal that survives a change of dataset, speaker population and recording setup.

---

## 4. Law and ethics

### 4.1 EU AI Act (Regulation (EU) 2024/1689, consolidated text as at 27 July 2026, read on the Commission's AI Act Service Desk)

- Article 3(39): an "emotion recognition system" is an AI system for "identifying or inferring emotions or intentions of natural persons on the basis of their biometric data". Recital 18 lists emotions such as happiness, sadness, anger, embarrassment and shame. It excludes mere detection of readily apparent expressions such as "a raised voice or whispering" unless they are used to infer emotions.
- Article 3(34): "biometric data" means personal data from specific technical processing "relating to the physical, physiological or behavioural characteristics of a natural person". Unlike the GDPR definition, it has no "unique identification" clause, so voice features used for inference plausibly count (my reading of the two texts).
- Whether inferring deception is inferring an "intention" under Article 3(39) is not settled by any text I read. I did not read the Commission's guidelines on prohibited practices on this point (UNVERIFIED). A cautious maintainer should assume a voice deception classifier may be treated as emotion recognition.
- Article 5(1)(f), prohibited: placing on the market, putting into service for this purpose, or using AI systems "to infer emotions of a natural person in the areas of workplace and education institutions", except for medical or safety reasons. The original Article 5 prohibitions have applied since 2 February 2025.
- Annex III, high-risk: point 1(c) "AI systems intended to be used for emotion recognition". Point 6(b) systems used by or for law enforcement "as polygraphs or similar tools". Point 7(a) systems used by competent public authorities in migration, asylum and border control "as polygraphs or similar tools". The Service Desk gives as an in-scope example a consular tool that gives officers veracity indicators during visa interviews (via search summary of the Service Desk page).
- Article 50(3): deployers of an emotion recognition system must inform the people exposed to it.
- Dates after the Digital Omnibus on AI (Regulation (EU) 2026/1744, published 24 July 2026, in force 27 July 2026, per law-firm summaries): Annex III high-risk obligations apply from 2 December 2027, Annex I from 2 August 2028 (Article 113 as amended, read).
- Exemptions: Article 2(6) research exemption for systems "specifically developed and put into service for the sole purpose of scientific research and development". Article 2(8) research and testing before market placement. Article 2(12) excludes free and open-source systems, "unless they are placed on the market or put into service as high-risk AI systems or as an AI system that falls under Article 5 or 50". So an open-source licence does not exempt a tool marketed for emotion recognition or lie detection.
- Recital 44: "serious concerns about the scientific basis of AI systems aiming to identify or infer emotions", citing "limited reliability, the lack of specificity and the limited generalisability".

### 4.2 Other rules a public tool should respect

- US Employee Polygraph Protection Act, 29 U.S.C. 2001(3): "lie detector" includes "a polygraph, deceptograph, voice stress analyzer, psychological stress evaluator, or any other similar device ... used ... for the purpose of rendering a diagnostic opinion regarding the honesty or dishonesty of an individual". The Act restricts private employers' use of such devices (the restriction itself is from general knowledge, not read here, UNVERIFIED in detail).
- GDPR: voice recordings of identifiable people are personal data. Article 9(1) special-category rules apply to biometric data "for the purpose of uniquely identifying a natural person" and to "data concerning health" (read). A deception score about a named person is itself personal data (general GDPR principle, not checked against a specific article).
- Dataset terms: most deception sets forbid redistribution and commercial use (section 2). Real-life Trial clips show real defendants, witnesses and exonerees.
- I did not check other national rules, such as US state biometric privacy laws (not researched).

### 4.3 Ethical reading

The evidence in section 3 means any output framed as "this person is lying" would be wrong often, and wrong unevenly across sex, native language and recording setup (Levitan et al. 2018 found different cues by group). Public framing as a lie detector would also overstate the science and invite the uses the EU and US rules target. An audit tool that tests what deception classifiers rely on is lower risk, provided its documentation states that intended purpose and the project does not ship a trained "lie detector" model. This is not legal advice.

---

## 5. Where an erasure-attribution method could add something real

### 5.1 Prior work on explainable deception detection from speech

- DecepBench (Braverman et al. 2025): SHAP and LIME over hand-crafted multimodal features on DOLOS, plus feature-removal ablations. Feature-level, not time-localised. Protocol unclear, erratum restricts how the SHAP figure may be read.
- Tutul et al. 2023 (ACII workshops): an explainable boosting machine on seven hand features (LIWC negations and function words, DAL pleasantness, a "creativity" score, filled pauses, maximum amplitude, maximum pitch) on CXD, accuracy 0.58. Used to study human trust, not to audit what a model relies on.
- DeceptionX and ThinkDeception (2026 preprints): multimodal language models that generate reasoning text. No faithfulness test is mentioned in the abstracts.
- Ilias, Soldner and Kleinberg (2022): explainability for text-only transformer deception models. They note that almost no prior work explained deep deception models (snippet only).
- General speech methods that fit the proposed tool: word-aligned audio-segment perturbation plus paralinguistic perturbations for speech classifiers, judged faithful and plausible (Pastor et al. 2024, EACL, abstract only). Spectrogram perturbation for per-token attribution in speech-to-text (SPES, Fucci et al., TACL 2026, snippet only). Shapley-based modality contribution (MM-SHAP, Parcalabescu and Frank 2023, ACL, snippet only, vision and language only).

### 5.2 What would be new

From my searches, nobody has published any of the following for speech deception:
1. A per-clip, per-word measure of how much a deception classifier's decision depends on prosody versus lexical content, validated with positive controls where the true answer is known.
2. A shortcut audit that erases whole sources (speech vs background or channel) and tests speaker-identity leakage, again with an injected-shortcut control.
3. Intervention tests of the meta-analytic cues (pitch, response latency, filled pauses) on trained models, compared across corpora.

What would not be new: another accuracy number on DOLOS or Real-life Trial, SHAP on openSMILE features, or generated "reasoning" explanations.

The tool's design fits well. It re-scores a fixed output under teacher forcing and measures the rise in surprisal when audio is erased. For a classifier the fixed output is the label. For an audio language model prompted with "Is the speaker lying? Answer yes or no", the fixed output is the answer token, so the same machinery applies unchanged.

### 5.3 Three falsifiable study designs with accessible data

Common rules for all three: speaker-grouped cross-validation (no speaker in both training and test), AUROC and UAR with bootstrap confidence intervals, pre-registered hypotheses and thresholds, and results reported whichever way they fall. Primary data is Real-life Trial (downloadable). MU3D and Bag-of-Lies are secondary and need signed agreements. A third option is a new consented recording with lies assigned at random within each speaker, one microphone and fixed questions, after ethics approval. Speaker identities for Real-life Trial may need to be derived. Guo et al. report 58 subjects in a 108-clip cleaned subset (via page summary), and whether the download includes speaker IDs is UNVERIFIED.

Target models: (a) text-only on the provided or Whisper transcripts, (b) frozen self-supervised encoder (WavLM, HuBERT or the Whisper encoder) with a linear probe, (c) an audio language model asked a yes or no deception question, scored under teacher forcing.

#### Study 1. Voice or words?

Question: when an "audio-only" deception classifier makes a decision, how much rests on prosody and how much on lexical content?

Interventions on each forced-aligned word span, with the output re-scored after each:
- E1, full erasure of the span.
- E2, prosody neutralised and words kept: resynthesise with flattened pitch, normalised energy and fixed duration.
- E3, words removed and prosody kept: low-pass filter or spectral smearing so the words become unintelligible while pitch, energy and timing stay. Check with ASR that the word error rate is high.

Measure: voice reliance index VRI = mean change under E2 divided by (mean change under E2 plus mean change under E3), per clip and pooled. Also the Spearman correlation between per-word attributions of model (b) and model (a).

Positive controls, required before any claim: a synthetic label defined by pitch (raise pitch by 3 semitones on a random half of clips) should give VRI near 1. A synthetic label defined by a keyword should give VRI near 0. If either control fails, the measure is not valid and the study stops there.

Hypothesis H1: self-supervised audio-only deception classifiers rely mainly on lexical content (pooled VRI below 0.5) and their word attributions correlate with the text model's (rho above 0.3). H1 is falsified if the lower 95 percent bound of VRI is above 0.5. Either outcome is publishable: a "no" means the voice carries more than the words for these models, a "yes" means "audio-only" results in the literature should not be read as vocal evidence.

#### Study 2. Shortcut audit: speaker, channel and background

Question: do deception classifiers trained on Real-life Trial use who is speaking and how the clip was recorded, rather than how it was said?

Tests:
- Background-only input: erase all speech found by voice activity detection, keep pauses and background, and train and test under the grouped split. Source-level erasure: separate speech from background and erase each whole source in turn, measuring the share of attribution mass on the background source.
- Speaker leakage: compare grouped and random splits with the same training size. Baselines that use only a speaker embedding or only predicted sex.
- Positive control: in a copy of the training data, add a faint fixed hum or a telephone-band filter to truthful clips only. The audit must find it (most attribution on the non-speech or hum source in at least, say, 80 percent of clips) before it is trusted on the real data.

Hypothesis H2: background-only AUROC is above 0.5 with a confidence interval that excludes 0.5, the random split beats the grouped split by at least 10 points, and the speaker-embedding baseline matches the deception model on the random split. H2 is falsified if background-only AUROC includes 0.5, the split gap is under 5 points, and background attribution mass is under 10 percent.

#### Study 3. Do the meta-analytic cues drive the models, and do they transfer?

Question: if a model has learned a real vocal deception cue, its response to that cue should have the same sign as the meta-analyses and the same sign across corpora.

Interventions on the answer audio: pitch up 1 and 2 semitones, 500 ms of added response latency, removal or insertion of filled pauses. Measure the change in the deceptive-class log-odds. Pitch and latency are reported to rise in lies (Sporer and Schwandt 2006). Train separately on Real-life Trial and on MU3D or Bag-of-Lies (or the new consented set), then test each model on the other corpus.

Hypothesis H3: cue sensitivities disagree in sign between corpora for at least two of the three cues, and cross-corpus AUROC is at most 0.60. H3 is falsified, which would be a positive scientific finding, if at least one cue has a significant effect of the same sign in both corpora and cross-corpus AUROC is above 0.60 with a confidence interval that excludes 0.5.

### 5.4 Honest limits of this plan

- Real-life Trial is small and confounded, so null results there are weak evidence. The second corpus needs paperwork.
- Prosody and lexical content are not fully separable. The E2 and E3 edits leave traces, which is why the positive controls carry the argument.
- Attribution shows what a model uses, not what is true about human deception. A model that uses pitch faithfully may still be using a dataset artefact.

---

## 6. Open items and UNVERIFIED claims

- Whether deception inference counts as inferring "intentions" under AI Act Article 3(39). Commission guidelines not read on this point.
- CSC licence fee, and current access routes for CXD, DSD and DDDM.
- Whether the DOLOS 3-fold protocol is subject-independent. The Guo et al. benchmark states subject-independent folds for its own runs.
- Mambreyan et al. 2022 numbers on the sex-only shortcut in Real-life Trial (snippet only).
- DecepBench's split and the scope of its erratum.
- The game show behind DOLOS is not named in the paper.
- NIJ Journal issue number (259 vs 260).
- Numbers marked "via page summary" (Guo et al. benchmark, SVC 2025, NIJ article) should be spot-checked against the PDFs before quoting in a paper.
- Whether the Real-life Trial zip contains speaker identity labels.

---

## 7. References

Speech deception, machine learning
- Hirschberg J. et al. (2005). Distinguishing deceptive from non-deceptive speech. Interspeech 2005, Lisbon, pp. 1833 to 1836. https://www.cs.columbia.edu/~julia/files/hirschberg_al_05.pdf. Read in full.
- Graciarena M., Shriberg E., Stolcke A., Enos F., Hirschberg J., Kajarekar S. (2006). Combining prosodic, lexical and cepstral systems for deceptive speech detection. ICASSP 2006, Toulouse. https://www.cs.columbia.edu/nlp/papers/2006/graciarena_al_06.pdf. Read in part (data split, Table 1, conclusions).
- Schuller B. et al. (2016). The INTERSPEECH 2016 Computational Paralinguistics Challenge: Deception, Sincerity and Native Language. Interspeech 2016, San Francisco. https://www.isca-archive.org/interspeech_2016/schuller16_interspeech.pdf. Read in part (sections 1.1, 2.1, 3, 4.1, Tables 1 and 3).
- Montacié C., Caraty M.-J. (2016). Prosodic cues and answer type detection for the deception sub-challenge. Interspeech 2016. https://www.isca-archive.org/interspeech_2016/montacie16_interspeech.pdf. Read in part (sections 2, 3, 5, 6).
- Levitan S. I. et al. (2016). Combining acoustic-prosodic, lexical, and phonotactic features for automatic deception detection. Interspeech 2016. https://www.cs.columbia.edu/speech/cxd/Papers/sarah_interspeech_16.pdf. Read in part (Tables 3 and 4, discussion).
- Mendels G., Levitan S. I., Lee K.-Z., Hirschberg J. (2017). Hybrid acoustic-lexical deep learning approach for deception detection. Interspeech 2017. https://www.cs.columbia.edu/speech/cxd/Papers/interspeech_deception17.pdf. Read in full (excluding references).
- Levitan S. I., Maredia A., Hirschberg J. (2018). Acoustic-prosodic indicators of deception and trust in interview dialogues. Interspeech 2018. https://www.cs.columbia.edu/speech/cxd/Papers/interspeech18.pdf. Read in full (excluding references).
- Chen X. L., Levitan S. I., Levine M., Mandic M., Hirschberg J. (2020). Acoustic-prosodic and lexical cues to deception and trust: deciphering how people detect lies. TACL 8, pp. 199 to 214. https://aclanthology.org/2020.tacl-1.14/. Abstract or snippet only (trusted vs mistrusted classifier F1 66.1).
- Pérez-Rosas V., Abouelenien M., Mihalcea R., Burzo M. (2015). Deception detection using real-life trial data. ICMI 2015, Seattle. DOI 10.1145/2818346.2820758. https://web.eecs.umich.edu/~zmohamed/PDFs/Trial.ICMI.pdf. Read in part (sections 3, 5, 6, Tables 3 to 6).
- Soldner F., Pérez-Rosas V., Mihalcea R. (2019). Box of Lies: multimodal deception detection in dialogues. NAACL 2019, pp. 1768 to 1777. https://aclanthology.org/N19-1175/. Read in part (sections 3 to 6, Tables 5 and 6).
- Gupta V., Agarwal M., Arora M., Chakraborty T., Singh R., Vatsa M. (2019). Bag-of-Lies: a multimodal dataset for deception detection. CVPR Workshops 2019. Abstract or snippet only. Dataset page https://iab-rubric.org/index.php/hsbd read.
- Lloyd E. P. et al. (2019). Miami University deception detection database. Behavior Research Methods 51(1), pp. 429 to 439. DOI 10.3758/s13428-018-1061-4. Abstract or snippet only. Repository https://sc.lib.miamioh.edu/handle/2374.MIA/6067 (snippet only).
- Guo X. et al. (2023). Audio-visual deception detection: DOLOS dataset and parameter-efficient crossmodal learning. ICCV 2023 (pages 22135 to 22145 per a search snippet). arXiv 2303.12745. Read in part (sections 3 and 5, Tables 1 to 4). Access page https://rose1.ntu.edu.sg/dataset/DOLOS/ read.
- Guo X. et al. (2024, v3 July 2025). Benchmarking cross-domain audio-visual deception detection. arXiv 2405.06995. Read in part (via page summary of the HTML, datasets and Tables II to V).
- Luna-Jiménez C. et al. (2022). Analysis of trustworthiness recognition models from an aural and emotional perspective. IberSPEECH 2022. DOI 10.21437/IberSPEECH.2022-17. Read in part (section 2, Table 1).
- Braverman E. et al. (2025). DecepBench: benchmarking multimodal deception detection. SICon 2025 (pp. 50 to 64 per snippet). https://aclanthology.org/2025.sicon-1.3/. Read in part (sections 3 and 4, Tables 1 to 3). Erratum noted from snippet only.
- SVC 2025: the first multimodal deception detection challenge (2025). arXiv 2508.04129. Read in part (via page summary). Venue name blank on the page, Dublin 27 to 31 October 2025.
- SVC 2026 challenge (2026). arXiv 2604.05748. Abstract only.
- Chou H.-C., Liu Y.-W., Lee C.-C. (2021). Automatic deception detection using multiple speech and language communicative descriptors in dialogs. APSIPA Transactions on Signal and Information Processing 10. Abstract or snippet only.
- Huang C.-H. et al. (2019). Mandarin deceptive dialogue corpus paper, Interspeech 2019 (exact title UNVERIFIED). Snippet only.
- Cai C. et al. (2024). MDPE: a multimodal deception dataset with personality and emotional characteristics. arXiv 2407.12274. Snippet only (Hugging Face card via search).
- Zhang J. et al. (2026). DeceptionX. arXiv 2606.11385. Abstract only.
- Song J. et al. (2026). ThinkDeception. arXiv 2606.18988. Abstract only.
- Tutul A. A., Chaspari T., Levitan S. I., Hirschberg J. (2023). Human-AI collaboration for the detection of deceptive speech. ACII 2023 Workshops and Demos. DOI 10.1109/ACIIW59127.2023.10388114. Read in part (sections I to III, Table I).
- Mambreyan A., Punskaya E., Gunes H. (2022). Dataset bias in deception detection. ICPR 2022. Snippet only, UNVERIFIED in detail.
- Karvat Camara M. et al. (2022, v2 2023). Can lies be faked? arXiv 2211.13035. Abstract only.
- Loconte R. et al. (2026). A persistent accuracy ceiling in automated verbal deception detection. arXiv 2610.12118. Abstract only.
- Ilias L., Soldner F., Kleinberg B. (2022). Explainable verbal deception detection using transformers. arXiv 2210.03080. Snippet only.

Speech explainability methods
- Pastor E., Koudounas A., Attanasio G., Hovy D., Baralis E. (2024). Explaining speech classification models via word-level audio segments and paralinguistic features. EACL 2024, pp. 2221 to 2238. arXiv 2309.07733. Abstract only.
- Fucci D. et al. (2026). SPES: spectrogram perturbation for explainable speech-to-text generation. TACL 2026. arXiv 2411.01710. Snippet only.
- Parcalabescu L., Frank A. (2023). MM-SHAP. ACL 2023, pp. 4032 to 4059. Snippet only.
- Yeh H.-C. et al. (2026). Who is speaking or who is depressed? A controlled study of speaker leakage in speech-based depression detection. arXiv 2604.14354. Abstract only.

Human judgement and cue meta-analyses
- Bond C. F., DePaulo B. M. (2006). Accuracy of deception judgments. Personality and Social Psychology Review 10(3), pp. 214 to 234. DOI 10.1207/s15327957pspr1003_2. Read in part (abstract, Table 2, experts paragraph).
- DePaulo B. M. et al. (2003). Cues to deception. Psychological Bulletin 129(1), pp. 74 to 118. Abstract or snippet only.
- Sporer S. L., Schwandt B. (2006). Paraverbal indicators of deception: a meta-analytic synthesis. Applied Cognitive Psychology 20(4), pp. 421 to 446. DOI 10.1002/acp.1190. Abstract only.
- Hauch V., Blandón-Gitlin I., Masip J., Sporer S. L. (2015). Are computers effective lie detectors? A meta-analysis of linguistic cues to deception. Personality and Social Psychology Review 19(4), pp. 307 to 342. Abstract only.
- Luke T. J. (2019). Lessons from Pinocchio: cues to deception may be highly exaggerated. Perspectives on Psychological Science. DOI 10.1177/1745691619838258. Abstract only.

Voice stress analysis
- National Research Council (2003). The Polygraph and Lie Detection, chapter 6. https://www.nationalacademies.org/read/10420/chapter/8. Read in part (one excerpt via search).
- Damphousse K. R., Pointon L., Upchurch D., Moore R. K. (2007). Assessing the validity of voice stress analysis tools in a jail setting. NCJ 219031. NCJRS abstract read.
- Damphousse K. R. (2008). Voice stress analysis: only 15 percent of lies about drug use detected in field test. NIJ Journal. https://nij.ojp.gov/topics/articles/voice-stress-analysis-only-15-percent-lies-about-drug-use-detected-field-test. Read in part (via page summary).
- Hollien H., Harnsberger J. D., Martin C. A., Hollien K. A. (2008). Evaluation of the NITV CVSA. Journal of Forensic Sciences 53(1), pp. 183 to 193. PMID 18279255. Abstract only.
- Harnsberger J. D., Hollien H., Martin C. A., Hollien K. A. (2009). Stress and deception in speech: evaluating layered voice analysis. Journal of Forensic Sciences 54(3), pp. 642 to 650. PMID 19432740. Abstract only.
- Eriksson A., Lacerda F. (2007). Charlantry in forensic speech science: a problem to be taken seriously. International Journal of Speech, Language and the Law 14(2), pp. 169 to 193. Secondary sources only.

Law
- Regulation (EU) 2024/1689 (AI Act), consolidated as at 27 July 2026, AI Act Service Desk pages for Articles 2, 3, 5, 50, 113, Annex III, Recitals 18 and 44. https://ai-act-service-desk.ec.europa.eu/en/ai-act/. Read in part (the cited provisions).
- Digital Omnibus on AI, Regulation (EU) 2026/1744, OJ 24 July 2026. Law-firm summaries read in part (Lewis Silkin, 27 July 2026). Regulation number from a search summary and the OJ link code L_202601744.
- 29 U.S.C. 2001 (Employee Polygraph Protection Act, definitions). https://www.law.cornell.edu/uscode/text/29/2001. Read in part (paragraph 3).
- GDPR Articles 4(14) and 9(1). https://gdpr-info.eu/. Read in part.

Dataset pages
- University of Michigan downloads page, https://web.eecs.umich.edu/~mihalcea/downloads.html. Read. Zip links checked with HTTP HEAD on 2026-12-27.
- CXD project pages, https://www.cs.columbia.edu/speech/cxd/ (index, design, forms). Read.
- LDC2013S09 catalog page was under maintenance. Details from a search summary of the LDC announcement.

---

## Appendix: search log (all on 2026-12-27, built-in web search unless noted)

1. ComParE 2016 deception sub-challenge baseline UAR
2. Columbia-SRI-Colorado deception corpus features and results
3. Columbia cross-cultural deception corpus
4. DOLOS dataset ICCV 2023
5. Bond and DePaulo 2006 meta-analysis
6. NIJ voice stress field study in a jail
7. Harnsberger and Hollien voice stress evaluations
8. EU AI Act Annex III polygraphs
9. Speech deception with self-supervised encoders (returned deepfake work only)
10. Real-life Trial 2015 dataset
11. Bag-of-Lies dataset
12. Box of Lies dataset
13. MU3D database and access
14. Deceptive speech with wav2vec, WavLM or Whisper (returned deepfake work mostly)
15. Explainable deception detection from speech with SHAP
16. Cross-corpus deception generalisation
17. Columbia TACL 2020 deception and trust
18. DeceptionX 2026
19. DecepBench SICon 2025
20. Mandarin deceptive dialogue corpus
21. Interspeech deception with pretrained audio encoders
22. DOLOS audio-only results
23. Dataset bias in deception detection (ICPR 2022)
24. Sporer and Schwandt 2006, twice
25. DePaulo et al. 2003
26. Digital Omnibus on AI adoption and dates
27. Speech classification explanations at word level (EACL 2024)
28. Spectrogram perturbation for speech-to-text (SPES)
29. MDPE dataset access
30. New audio deception datasets 2024 to 2026
31. Bag-of-Lies licence page (also one Firecrawl search)
32. MU3D 2019 publication
33. CSC on LDC
34. DSD access
35. Deception with Whisper or wav2vec embeddings on CXD or DSD
36. National Research Council 2003 on voice stress (also one Firecrawl search for the exact quotation)
37. Eriksson and Lacerda 2007
38. Luke 2019
39. Hauch et al. 2015
40. Word-level attribution for speech deception classifiers (none found)
41. Speaker leakage and shortcut learning in deception detection
42. MM-SHAP
43. Commission guidelines on Article 5(1)(f) and lie detection (not resolved)
