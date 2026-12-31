# AYL, a hostile review

Reviewed on 2026-12-30, branch `waysV2`, latest commit `26f037f`. The reviewer read the code, the docs, the research notes, the pre-registrations, the reports and the result files listed in the brief. Nothing in the repository was edited. No GPU job was run. The CPU test suite for AYL was run once on two cores (`tests/ayl`, 35 passed in 67.18 s), and two small CPU checks were run on synthetic audio from the repository's own generator. They are listed in the appendix so anyone can repeat them.

Line numbers refer to the files as they stand at that commit. "My arithmetic" marks a number I computed. "Background knowledge" marks a point that is standard in the field but is not sourced in the repository files.

## The verdict in one paragraph

AYL is a carefully built measuring instrument for a test that has never been run on a single human being. Every number in its docs describes the instrument on synthetic or read speech with assumed answer times. None describes whether the test works on people. Its name promises lie detection, its docs promise "never a verdict", and its terminal output prints a ranking of items that is the concealed-information verdict under another label. The protocol leaves out the controls the reaction-time concealed-information literature relies on, its capture window cuts off the slow answers that the one cited spoken study says concealment produces, and its legal section omits the California statute that reaches private individuals. Next to it, a model study trained a lie classifier that failed its primary test (AUROC 0.454) and scored below a one-number pitch baseline (0.651). It also departed from its own pre-registration in the permutation test, and its cue model detects editing traces rather than cues. The project keeps training bigger models anyway. The honest parts are real: published nulls, dated pre-registrations, local processing, fixed words. But they do not add up to a product, and least of all to "the best product that has ever existed".

## Ranked list

| Rank | Severity | Area | Flaw |
|---|---|---|---|
| 1 | Fatal | Science, claims | No human has ever taken the test. All validation is synthetic, and the answer-time model is assumed |
| 2 | Fatal | Naming, framing, law | The name says "are you lying", the docs say "never a verdict", the output prints the verdict as a ranking |
| 3 | Fatal | Science | The protocol has no targets, no fillers, no attention check, no stakes, no item baseline, and no defence against an easy, documented countermeasure |
| 4 | Severe | Engineering, science | The 3 s capture window cuts off or truncates slow answers, which is where the effect should be |
| 5 | Severe | Privacy, law | No consent step, a general-purpose API for any items and any audio, California Penal Code 637.3 missing, EPPA understated |
| 6 | Severe | Science, claims | The cue model learns editing traces, fails its own artefact rule, and is logged as "H1 passed" |
| 7 | Severe | Product direction | The lie classifier failed, yet larger training continues and a "final model" is planned, against what the docs say AYL is |
| 8 | Severe | Statistics | The analysis departs from its pre-registration without a dated note: clip-level permutation, a constant p of 0 fed into the multiplicity correction, a failed-control null not labelled as the plan requires |
| 9 | Severe | Statistics, claims | The court-set audit pools scores over badly unbalanced folds, both of its positive controls failed, and the docs still use it as the design's reason |
| 10 | High | Market, science | Voice adds measurement error to a test that already exists, free and offline, with key presses. No evidence that voice adds anything |
| 11 | High | Engineering | The noise check reports 3.6 to 5.6 dB for short answers recorded at 30 dB and warns that the numbers are unreliable |
| 12 | High | Usability, installation | Linux and arecord only, Python 3.12 only, git-branch install of the whole WAYS stack, dead missing-extra guard, sessions of at least about 8 minutes, no mic check |
| 13 | Medium | Explanations | One edit removes the delay by construction, the edits leak into each other, and the edited values carry no interval |
| 14 | Medium | Statistics | The permutation test ignores the block schedule and serial drift. Four p-values are printed side by side |
| 15 | Medium | Claims | Several doc statements are wrong, stale or selective (one citation compares other conditions, the "not checked below 20 dB" line is wrong, a spoken CIT dataset is not mentioned, the privacy claim is wider than its test) |
| 16 | Medium | Engineering | Smaller bugs: "Nothing is saved" printed with `--summary-out`, a wrong message for a mistyped choice, hidden arecord errors, a timeout that can mask the report |
| 17 | Medium | Tests | Tests share the simulator's assumptions, have weak thresholds, use no real speech and import research scripts |
| 18 | Medium | Ethics | A "final model" trained on identifiable court defendants with verdict labels |
| 19 | Low | Claims | Small-sample checks quoted as if conclusive (0 of 15, 18 of 20, synthetic vowels) |
| 20 | Low | Packaging, naming | "Production/Stable" on a distribution that ships a 0.1.0.dev0 research tool, and no word on AYL on the package page |

## The flaws in detail

### 1. No human has ever taken the test (Fatal)

**What it is.** The spoken card test has never been run on a person. Not by the maintainer, not by volunteers. Every result in `experiments/results/ayl/` that concerns the card test comes from synthetic vowels, LibriSpeech cuts or simulated sessions.

**Evidence.**
* `docs/dev/ayl-report.md` line 113: "The live Stage 0 run needs your microphone and your voice, so it is yours to do." Line 116: "Stage 1, the study with other people, is outside this brief."
* `research/ayl/voice-design.md` lines 76 to 80 plan Stage 1 with "At least 30 consented participants", half with and half without knowledge, compared "against a key-press version". None of it exists.
* `experiments/results/ayl/scoring.json`, key `latency_model`: "lognormal median 0.8 s, log-sd 0.25 (assumed)". The same generator drives `experiments/ayl/sim_stream.py` line 23 and `tests/ayl/test_cit.py` line 10. The calibration (false alarms of 4.75 to 6 percent) and the power (87 percent at 150 ms with 20 rounds) are properties of that assumed distribution, not of people.
* `docs-src/ayl.md` lines 60 to 62: "A real spoken 'no' starts more softly, so your own run is the first check on that."

**Why it matters.** The docs call the parts "checked", and they are, as an instrument. But the claim a user cares about, that the timing of a spoken "no" differs between a chosen item and the rest, has no AYL evidence at all. The user is the validation study. A public tool that asks its users to be its first test subjects is not a finished product.

**Fix I would demand.** Run Stage 1 as pre-registered, with a no-knowledge group, the key-press comparison and a countermeasure arm. Before that, run a hardware loopback test (a speaker playing a click at a known time into the microphone) to measure display-to-capture delay and jitter on real machines.

**Evidence that the fix works.** A result file with at least 30 consented participants, an AUROC for knowledge against no knowledge with a case-level interval whose lower bound is above 0.5, the false-positive rate in the no-knowledge group, and the observed distribution of spoken "no" latencies replacing the assumed log-normal in every simulation.

### 2. The name promises a lie detector, the docs deny it, the output delivers its verdict as a ranking (Fatal)

**What it is.** The product is called "Are You Lying". The docs say it "never says whether anyone lied" (`docs-src/ayl.md` line 4, `ayl/cli.py` line 14). But the report prints the items "in order of how much later the answers to them began" (`ayl/live.py` lines 137 to 139), with or without the person's choice. In a concealed-information test, "this is the item the person reacts to" is the conclusion. Leaving out the word "lie" does not change what the ranking says.

**Evidence.**
* `experiments/results/ayl/runner.json`: with a planted 150 ms delay, `chosen_ranked_first` is 0.9333. `scoring.json` at 20 rounds and 150 ms: 0.9467. The ranking is built to name the concealed item.
* The "no verdict" tests only search for words: `tests/ayl/test_live.py` line 61 and `tests/ayl/test_cit.py` line 52 check that "liar", "deceptive", "truthful" and "guilty" do not appear. A ranking with the chosen card on top passes.
* The README header is "Are You Lying features" (`README.md` line 322), and `ways/cli.py` line 19 advertises them under that name.
* The project's own market review says it at `research/notes/ayl-market.md` line 216: "Its name works against its framing", and cites the Massachusetts definition covering any test "purporting to assist in or enable the detection of deception" (line 142).

**Why it matters.** Users who come for "are you lying" expect an answer about a person. Regulators read the purpose from the name and the use, not from a disclaimer. Anyone using AYL as an interrogation prop can point at the top line of the ranking. The market review documents that props work at chance accuracy (line 50, line 214).

**Fix I would demand.** Rename the user-facing feature to say what it measures ("spoken recognition test" or similar) and keep "AYL" at most as a module name. In the default self-test mode, print the ranking only after the person enters their own choice, and introduce it with a sentence that says it ranks timing differences, not truthfulness. Remove the ranking from any mode that runs on someone else.

**Evidence that the fix works.** A small comprehension check: show the output to people who have not seen the docs and measure how many read it as a lie verdict, before and after the change.

### 3. The protocol lacks the controls a concealed-information test needs (Fatal)

**What it is.** The card test asks "Was it the X?" for six cards, 20 times each, and the answer is always "no" (`ayl/live.py` lines 23, 171 to 173). It compares the chosen card with the other five pooled (`ayl/cit.py` lines 105 to 132).

**Evidence and gaps.**
* No target items (an item that needs a different answer) and no fillers. With a fixed answer, a person can say "no" on a rhythm without reading the item. Reaction-time concealed-information tests use targets and fillers to force processing and to screen inattentive sessions (background knowledge). The design file never mentions them (`research/ayl/voice-design.md` line 47).
* No item baseline. The items are not interchangeable. "ace" is the only non-number in `CARDS` (`ayl/live.py` line 23), and the item word comes last in the question, so reading time and salience differ by item. A single-person test cannot counterbalance item identity across people, and no no-knowledge session exists to measure per-item latency.
* The person picks the probe. People tend to pick salient items, so salience and choice are mixed.
* Nothing is at stake and there is nobody to conceal from. The examiner and the examinee are the same person. The docs admit a difference "can come from recognising the card, from effort or from chance" (`docs-src/ayl.md` lines 20 to 21). That is true, and it means the test measures recognition of something you just chose, not lying.
* Countermeasures are left out of the docs. `docs-src/ayl.md` lines 14 to 16 quote the reaction-time meta-analysis effect (d = 1.049 over 114 studies). The same abstract says reaction-time measures "are susceptible to countermeasures", and the project verified that sentence (`research/notes/verified-citations.md` line 11). The deep research note reports that 360 practice trials shrank a 109 ms lie gap to 16 ms (`research/notes/ayl-model-deep-research.md` line 19). Slowing down every "no" a little, or one irrelevant item a lot, defeats the primary measure, and nothing in the protocol detects it.

**Why it matters.** Without these controls, a positive result cannot be told apart from item effects, choice effects and strategy. A negative result cannot be told apart from inattention.

**Fix I would demand.** Add a target item answered "yes" and filler trials, with an exclusion rule for sessions that miss targets. Add a no-knowledge mode with the same items to estimate per-item baselines. Rotate the item set. Print the countermeasure finding in every report.

**Evidence that the fix works.** In no-knowledge sessions, per-item d near zero for every item. In the countermeasure arm of Stage 1, the measured drop in AUROC.

### 4. The 3 s window cuts off the slow answers (Severe)

**What it is.** Each answer is captured from 0.3 s before the question to 3.0 s after it (`ayl/live.py` lines 24, 25 and 115). A voice that starts at or after 3.0 s is never captured, so `measure_answer` returns nothing and the trial is excluded as "no voice after the question" (`ayl/cit.py` line 49). A voice that starts just before 3.0 s has its length cut. The exclusion for latencies above `MAX_LATENCY = 5.0` (`ayl/cit.py` line 15) can never fire.

**Evidence.** My check (appendix, check A) placed a 0.4 s synthetic vowel at known latencies in a window built the way `live.py` builds it. At 2.0 s and 2.6 s the measured length was 0.401 and 0.398 s. At 2.8 s it was 0.198 s and at 2.9 s it was 0.098 s, and neither trial was excluded. A start at 3.1 s or later cannot be placed in the window at all. The only spoken study the docs cite puts the mean answer time when concealing at 2134 ms (`docs-src/ayl.md` line 17, `research/notes/verified-citations.md` line 13). With any spread around that mean, a share of concealing answers will fall past 3.0 s. The simulated sessions never test this, because their latencies centre on 0.8 s (`experiments/ayl/sim_stream.py` line 23).

**Why it matters.** The slowest answers to the chosen item are the effect. Dropping them as "no voice" censors the effect toward zero and mislabels the reason. Truncated lengths make the length measure fall as latency rises, a pure artefact.

**Fix I would demand.** Capture until the voice ends or up to a ceiling such as 6 s, flag censored trials as censored, and use a statistic that handles censoring or at least reports how many probe and irrelevant trials were censored.

**Evidence that the fix works.** A test with synthetic latencies from 2.5 to 5 s that recovers latency and length within the stated error, with no "no voice" exclusions.

### 5. No consent, a general API, and a legal section that leaves out the law that matters most (Severe)

**What it is.** Nothing in AYL asks who is answering or whether they consented. The runner is built for "a microphone or ... any audio source" (`ayl/live.py` lines 1 to 2), `card_test` takes any list of `items` (line 169), and `run_session` takes any `ask` and `capture` (line 105). Swap the cards for details of an incident and it is a forensic concealed-information test on another person.

**Evidence.**
* A search of `docs-src/ayl.md`, `README.md` and `docs/pypi.md` for "consent" and "637.3" returns nothing.
* California Penal Code 637.3 bars any person in the state from using a system that examines "voice stress patterns of another person to determine the truth or falsity of statements" without "express written consent given in advance", with at least $1,000 per violation (`research/notes/ayl-market.md` line 140). The market review asked for this to be added (line 238). It was not.
* The docs say the EPPA "limits how employers may use one" (`docs-src/ayl.md` lines 94 to 96). The project's own review says private employers have no exemption for voice tools at all (`research/notes/ayl-market.md` line 128 and line 138), and that the rule applies "whether or not an opinion on honesty or dishonesty is specifically rendered" (line 138). "Limits" understates a ban.
* No list of prohibited uses (employees, applicants, claimants, students, suspects), although the review asked for one (line 236).
* EU rules were removed from the docs "at your request" (`docs/dev/ayl-report.md` line 97). A public tool is used outside the US, and the EU AI Act bans emotion inference at work and in education (`research/notes/ayl-market.md` line 146).
* The "numbers only" summary file holds the item ranking (`ayl/live.py` line 162), and the test accepts item names in it (`tests/ayl/test_live.py` line 125). That ranking is the most sensitive inference the session produces.

**Why it matters.** Under 637.3 liability falls on the user, including private individuals, and refusing to print a verdict does not change the purpose (`research/notes/ayl-market.md` line 212). A public tool that makes the regulated use one function call away, with no consent step and no warning, leaves its users exposed.

**Fix I would demand.** Before the first question, ask whether the person answering is the person running AYL. If not, require a typed confirmation that written consent was given in advance, and refuse to run without it. Print the prohibited uses in `ayl info`, at the start of every session and in the package description. Add 637.3, the EPPA "whether or not an opinion" wording and the EU Article 5 restriction to the docs. Leave the ranking out of the summary file unless the person asks for it by name. Have a licensed lawyer read the legal section, since the market review says it is not legal advice (line 5).

**Evidence that the fix works.** Tests that a session refuses to start without the consent answer, and that the summary file holds no item names by default. A docs grep that finds each statute.

### 6. The cue model learned editing traces, and the log says it passed (Severe)

**What it is.** The model study's cue model was trained to find planted pauses, fillers, pitch rises, rate changes and loudness steps. It finds planted cues almost perfectly but not real ones, and by the pre-registration's own rule several outputs are artefact detectors.

**Evidence.**
* `experiments/results/ayl/cues_test.json`, `real_pitch.auc`: 0.5344 (interval 0.5189 to 0.5491) on natural pitch rises of 2 semitones or more, against `strength_curves.pitch_up` 0.9994 for planted rises of only 0.5 semitones.
* `filtered.lowpass_60` (speech removed): `pause` AUC 0.8349, `louder` AUC 0.8086 and `auc_vs_sham` 0.8835. `research/ayl/model-prereg.md` lines 151 to 153: "A cue the model still detects in the 60 Hz copy, where speech is gone, is an artefact detector."
* `experiments/results/ayl/lie_study.json`, `positive_control_pitch`: AUROC 1.0 on the planted pitch copy and still 0.9885 after pitch normalisation. `passed` is false. The progress file reads this as "the cue model reading the vocoder's trace rather than pitch" (`docs/dev/ayl-model-progress.md` line 50).
* Yet `cues_test.json` says `"H1_rule_met": true`, and the progress file says "H1 passed on planted cues" (`docs/dev/ayl-model-progress.md` line 53).
* `experiments/ayl/lie_study.py` line 346 sets the H1 "p-value" to 0.0 when the rule is met and 1.0 when it is not, and feeds that into the step-down multiplicity correction.

**Why it matters.** H1 was meant to show that the model detects cues. What it shows is that the model detects the editing pipeline. Calling it a pass makes a validity failure look like a success, and a binary passed off as a p-value takes part in a multiplicity correction it has no place in.

**Fix I would demand.** Report H1 as "rule met, artefact control failed" in every summary. Gate any future cue model on the natural-cue test and the 60 Hz control, not on planted frames. Replace the 0 or 1 with a real test statistic, or take H1 out of the corrected family and say why in a dated note.

**Evidence that the fix works.** For the matched-processing model now training: natural pitch AUC well above 0.534, and AUCs near 0.5 for every cue in the 60 Hz copy.

### 7. The lie classifier failed, and the project is building a bigger one (Severe)

**What it is.** The pre-registered voice lie model did worse than chance on its point estimate and worse than a single pitch number. The project's answer is a whisper-large-v3 cue model trained for 100,000 steps and a "final model" for the maintainer.

**Evidence.**
* `experiments/results/ayl/lie_study.json`: `H2_voice.auroc` 0.4541 (0.3223 to 0.6723), permutation p 0.7552, fold seeds 12 to 15 between 0.4585 and 0.5011. `exploratory.median_pitch_only` 0.6512 (0.4968 to 0.7622). `exploratory.cue_output_model` 0.3967. `H3_cue_training.diff` -0.0689.
* `docs/dev/ayl-model-progress.md` lines 58 to 62: the cue-large run takes "about a day". An untracked folder `experiments/results/ayl-cues-large/` shows it running. The GPU read 100 percent busy and 14,359 MiB in use when checked.
* `research/ayl/model-prereg.md` lines 257 to 258: "The final model sent to the maintainer is the H6 procedure's choice refitted on all 121 clips."
* `docs-src/ayl.md` lines 87 to 88: "it is why AYL measures within one person instead of training a lie classifier."

**Why it matters.** The docs describe one product and the repository is building another. The deep research note predicted this exact outcome ("a cue detector that works and a lie detector that is weak or null", `research/notes/ayl-model-deep-research.md` line 3), and the result matched. Training a larger model on the same 121 clips cannot fix a ceiling set by the data, and the pre-registration says a true test on new data "waits on more data" (`research/ayl/model-prereg.md` lines 51 to 55). This is sunk cost.

**Fix I would demand.** Freeze lie-classifier work until a second, consented, speaker-grouped dataset is in hand, or write a dated decision memo that explains what a bigger encoder could change given H2, H3 and the median-pitch result. Make the docs say plainly which models exist, that none is shipped, and that the voice lie model failed.

**Evidence that the fix works.** The docs, the progress file and the package agree on what AYL is. No lie model weights in any release.

### 8. The analysis departs from the pre-registration without saying so (Severe)

**What it is.** Three departures, none with the dated note the pre-registration requires (`research/ayl/model-prereg.md` lines 5 to 7 and 211 to 212).

**Evidence.**
* Permutation unit. The plan says "the case is the unit of the permutation test" (`research/ayl/model-prereg.md` line 35). The code shuffles clip labels: `null = np.array([fn(rng.permutation(y)) for _ in range(n)])` (`experiments/ayl/lie_study.py` line 270). In this set "25 of the 32 named cases have one label only" and "One case holds 32 clips, 22 of them deceptive" (`research/ayl/model-prereg.md` lines 33 to 34). Shuffling clips breaks that structure and gives a null that is too narrow. The only lie hypothesis that passed, H5 (words, p 0.004995, corrected p 0.01998 in `lie_study.json`), rests on that null. Its case bootstrap lower bound (0.5603) is above 0.5, so H5 may survive, but the reported p is not the pre-registered test.
* The constant p of 0 for H1 (flaw 6).
* The control rule. "If a positive control fails, the matching null result is reported as uninterpretable" (`research/ayl/model-prereg.md` lines 172 to 173). Both controls failed (`positive_control_pitch.passed` false, `positive_control_hum.passed` false, hum manipulation share 0.1226 against 0.9 required). The progress file still reports "H2 failed" (line 46) with no "uninterpretable" label. The pitch control did show the model is sensitive to planted pitch, so the null is arguably informative, but that is an argument the plan forbids without a note.
* H5 also has an untested confound. The words model is a general LLM reading transcripts of real, sometimes widely reported, trials. Whether it recognises cases and knows their outcomes was never probed. It called 0.9008 of clips deceptive (`share_called_deceptive`), and it was never compared with the median-pitch baseline that matched it in size (0.6512 against 0.6448).

**Why it matters.** A pre-registration is worth only as much as the discipline of following it. These departures all point toward cleaner-looking results.

**Fix I would demand.** Rerun the permutation tests with labels shuffled at the level of cases, log a dated departure, and rebuild every affected number. Label the H2 null as the plan requires, with the argument for why it still informs. Add a contamination probe for the words model, for example asking it to name the case or the outcome from the transcript, and a paired test of words against median pitch.

**Evidence that the fix works.** A new `lie_study.json` with case-level permutation p-values and a dated note in the departures section.

### 9. The audit that the docs lean on cannot carry the weight (Severe)

**What it is.** The earlier audit of the court set pooled out-of-fold scores across five grouped folds whose label mix varied wildly, and both of its positive controls failed. The docs still present it as the reason for AYL's design.

**Evidence.**
* `experiments/results/ayl/audit_diagnostics.json`, `fold_labels`: [10, 22], [8, 15], [10, 12], [19, 3], [13, 9]. The channel classifier's per-fold AUROCs run from 0.759 down to 0.145, and its pooled value is 0.378 (0.214 to 0.521), below chance. The words classifier pools to 0.643 while its per-fold mean is 0.709. Pooling scores from models fitted on folds with different base rates is known to distort AUROC, and a pooled value well below 0.5 is a typical symptom (background knowledge). The later model study switched to stratified grouped folds (`research/ayl/model-prereg.md` line 111), which is a silent admission.
* `experiments/results/ayl/audit.json`, `q5_controls.hum.passed` false and `q5_controls.word.passed` false.
* `docs-src/ayl.md` lines 85 to 88: "Both positive controls failed ... That is the result, and it is why AYL measures within one person instead of training a lie classifier."

**Why it matters.** A null from an audit whose controls failed cannot justify anything, and the design reason should come from the literature, which supports it well (`research/notes/ayl-model-deep-research.md` line 3). Quoting a distorted 0.573 and 0.643 in public docs also invites the next reader to cite them.

**Fix I would demand.** Rerun the audit with stratified grouped folds or report per-fold AUROC, mark the old numbers as superseded, and rewrite the docs paragraph to rest the design on the cited meta-analyses.

**Evidence that the fix works.** A rerun in which the channel classifier sits near 0.5 and pooled and per-fold values agree.

### 10. Voice adds error to a test that already exists with key presses (High)

**What it is.** The one new thing AYL brings is the spoken answer. Its primary measure is still a reaction time. A key press measures reaction time with no voice detection, no noise floor, no codec and no microphone.

**Evidence.**
* The market review: maintained, free, offline response-time concealed-information software already exists (`research/notes/ayl-market.md` line 112).
* The planned comparison "against a key-press version of the same test" (`research/ayl/voice-design.md` line 79) was never run.
* Measurement error grows fast with noise: at 10 dB, the 95th percentile of within-session onset spread is 19.5 to 55.9 ms (`experiments/results/ayl/measures__test.json`, `snr10_*`, `onset_spread_abs_p95_ms`). At 20 rounds a 50 ms effect is flagged in 0.187 of sessions (`scoring.json`).
* Pitch and loudness of a single spoken "no" have never been measured across probe and irrelevant items by anyone: "No study found in these searches measured the pitch, loudness or voice quality of spoken denials across probe and irrelevant items" (`research/ayl/voice-design.md` lines 36 to 38). Loudness depends on automatic gain control, which the design says must be off (`research/ayl/voice-design.md` lines 103 to 104), and `ayl/live.py` never checks or warns.

**Why it matters.** Unless voice is shown to beat or match key presses, AYL is a noisier copy of existing free software, presented under a more alarming name.

**Fix I would demand.** Run the key-press arm in Stage 1. Offer a key-press mode in AYL. Warn about automatic gain control and treat loudness as unusable when it is on.

**Evidence that the fix works.** A paired AUROC, voice against key press, in the same participants.

### 11. The noise check raises false alarms on short answers (High)

**What it is.** `snr_check` takes the 90th percentile of frame energy over the whole 3.0 s answer window as the speech level (`ayl/live.py` line 102). A one-word "no" fills about a tenth of that window, so the 90th percentile lands on background.

**Evidence.** My check (appendix, check B) placed synthetic vowels at a true 30 dB signal to noise. The estimate was 3.6 dB for a 0.2 s answer, 5.6 dB for 0.3 s, 29.9 dB for 0.4 s and 30.7 dB for 0.6 s. Below 20 dB the report says "Treat the numbers below as unreliable" (`ayl/live.py` lines 134 to 135). The runner validation never saw this because its simulated answers are 0.45 s long (`experiments/ayl/synth.py` line 41, `speech_cut(..., dur=0.45)`).

**Why it matters.** Users in quiet rooms who answer briskly are told their session is unreliable. Either they lose trust or they learn to ignore the one warning that matters.

**Fix I would demand.** Measure the speech level over the frames the voice detector marks as speech.

**Evidence that the fix works.** A test with answers of 0.15 to 0.6 s at 10, 20 and 30 dB that recovers the true value within 2 dB.

### 12. Hard to install and hard to run for a "public tool" (High)

**Evidence.**
* Linux only, through `arecord` (`ayl/live.py` lines 33 to 34, `docs-src/ayl.md` lines 32 to 33). No macOS, no Windows, no browser, no phone. The market review itself says browser peers exist and asks for a browser or phone build "before calling AYL easy to use" (`research/notes/ayl-market.md` lines 218 and 264).
* Python 3.12 or newer only (`pyproject.toml` line 10).
* Install from a git branch (`docs-src/ayl.md` line 26). That pulls the whole WAYS stack: torch, transformers, huggingface_hub, jiwer, pandas, matplotlib and an `openai` client (`pyproject.toml` lines 12 to 24), none of which the card test needs except torch for the voice detector. The AYL docs give no CPU wheel index, unlike the main README (`README.md` line 122), so a default Linux install fetches the large GPU build of torch.
* The in-tool hint points to a PyPI install, `pip install "whatareyousaying[ayl]"` (`ways/cli.py` lines 19 and 409), while the README says to "Install it from GitHub" (`README.md` line 118).
* The missing-extra guard is dead. `ways/cli.py` lines 406 to 409 catch an `ImportError` from `ayl.cli`, but `ayl/cli.py` imports only `argparse`, `sys` and the version. A missing `silero_vad` only shows up inside `speech_regions` (`ayl/measure.py` lines 20 and 35), after the person has picked a card and answered the first question, as a raw error.
* At least about 8.3 minutes per default session (my arithmetic: 6 cards by 20 rounds is 120 questions, each waiting the 3.0 s window plus a mean pause of 1.15 s, per `ayl/live.py` lines 25 and 118 to 119), before measurement time and the explanation step, which is on by default (`ayl/cli.py` line 43).
* No device list, no level meter, no microphone test. The noise level is reported only after the session (`ayl/live.py` line 133).
* No file input in the CLI, so the user cannot check AYL on their own recording.

**Why it matters.** The people a public, honest tool should reach are not Linux terminal users with Python 3.12 and gigabytes to spare.

**Fix I would demand.** A light install that depends only on numpy, scipy, librosa and the voice detector. Cross-platform capture. A 30-second microphone check with a level meter before the session. A short mode (for example 10 rounds) with its power stated from `scoring.json` (0.54 at 150 ms). A working missing-extra message. A browser build that keeps the no-write and no-network tests.

**Evidence that the fix works.** Continuous-integration runs of install and a scripted session on Linux, macOS and Windows, with install size and time to first result measured.

### 13. The explanations remove the effect by construction and leak into each other (Medium)

**Evidence.**
* The timing reset sets every latency to the median, so the latency difference goes to zero by design (`ayl/explain.py` lines 42 to 50). The docs admit it (`docs-src/ayl.md` lines 72 to 73).
* Cross-talk. `experiments/results/ayl/explain.json`: in sessions with no effect, the pitch edit alone moves the latency d from 0.020 to 0.189. In the 2-semitone case, the timing reset moves the pitch d from 0.526 to 0.743, and the noise edit moves it to 0.654. These shifts are as large as the real-lie effects the deep research note reports (pitch d about 0.2, `research/notes/ayl-model-deep-research.md` line 3).
* Validated on 10 sessions of 12 rounds (`explain.json` keys `sessions` and `rounds`), while the default is 20 rounds.
* The terminal prints the edited values with no interval (`ayl/live.py` lines 146 to 152), which breaks the promise that every difference comes "with its uncertainty" (`ayl/cli.py` lines 13 to 14).
* The leave-one-out influence is computed (`ayl/explain.py` line 115) and never shown.

**Fix I would demand.** Report a cross-talk band measured on no-effect sessions, intervals for every edited value, and either show the influence or drop it. Validate at 20 rounds on at least 100 sessions.

**Evidence that the fix works.** A new `explain.json` with the band and intervals, and a report that prints them.

### 14. The permutation test ignores the schedule, and four p-values invite cherry-picking (Medium)

**Evidence.** The schedule is block-randomised, each round asking every item once (`ayl/cit.py` lines 23 to 33). The permutation test shuffles labels freely across all 120 trials (`ayl/cit.py` lines 123 to 126). Real sessions drift with practice and fatigue. The false-alarm calibration was done on independent draws with no drift (`tests/ayl/test_cit.py` line 10), so it cannot show the test holds its level under drift. The report prints a p-value for all four measures side by side (`ayl/cit.py` lines 164 to 171), so a user can pick whichever one is small.

**Fix I would demand.** Permute within rounds. Simulate drift and serial correlation. Print the secondary measures without p-values or with a stated correction.

**Evidence that the fix works.** False-alarm rates at the 5 percent level under drift simulations.

### 15. Doc claims the evidence does not support (Medium)

* The spoken-study figures compare instruction conditions, not items. `docs-src/ayl.md` lines 16 to 17 say spoken answers slow down "when someone conceals a card they picked (2134 ms against 1112 ms when revealing it)". Those are condition means for concealing, faking and revealing (`research/ayl/voice-design.md` lines 34 to 35). AYL measures chosen item against other items within one condition. The cited numbers say nothing about the size of that contrast.
* `docs-src/ayl.md` lines 33 to 34 say 20 dB is "the level below which its timing was not checked". It was checked at 10 dB (`measures__test.json`, four `snr10_*` conditions), and the docs quote those numbers at line 64.
* "No audio, transcript or log is written" (`docs-src/ayl.md` line 4) is wider than the test. The guard patches `builtins.open`, `np.save`, `soundfile.write`, `wave.open` and `socket.socket` (`tests/ayl/test_live.py` lines 16 to 36). Writes through `os.open`, `torch.save`, or `pathlib` (which in Python 3.12 calls `io.open` directly, background knowledge) are not caught. Line 76 of the docs states the narrower truth, and line 4 should match it.
* "The measures, the scoring and the explanations were checked on audio with a known answer" (`README.md` line 334). The known answers are synthetic or planted (flaw 1).
* The novelty claims overreach. The design says "The spoken version is almost untested" (`research/ayl/voice-design.md` line 33), and the market review calls AYL "the only open voice concealed-information test found" (`research/notes/ayl-market.md` line 190). Yet the project's own deep research note lists a 130-person, 690-minute concealed-information dataset with speech, to be released on acceptance (`research/notes/ayl-model-deep-research.md` line 92). It appears in neither the docs nor the market review.
* The docs are stale on the model study. Nothing in `docs-src/ayl.md` or `README.md` mentions the failed voice lie model (0.454) or the words result (0.645).
* The docs leave out the countermeasure finding that the project verified (flaw 3).

**Fix I would demand.** Correct each line, add the model study and the spoken dataset, and rerun the fact-check.

**Evidence that the fix works.** A fact-check pass with no mismatches against the result files and the cited sources.

### 16. Smaller bugs (Medium)

* `ayl/live.py` line 173 prints "Nothing is saved." before the session even when `--summary-out` is set. The fact-check fixed only the end-of-session line (`docs/dev/ayl-report.md` line 74).
* A typed choice that is not in the list (for example "the ace" or "seven") gives `result = None` (`ayl/live.py` line 122) and the report says "No chosen item was entered" (line 142), which is false.
* `arecord` errors go to `DEVNULL` (`ayl/live.py` line 38), so a wrong device shows up only as a generic timeout message (line 66).
* `close()` calls `self.p.wait(timeout=2)` inside a `finally` (lines 84 and 191). If arecord does not exit in time, `TimeoutExpired` escapes and the report is never printed.
* The report says the numbers "are written" (line 155) before the file is opened (lines 193 to 195). A failed write leaves a false message.
* `--rounds` is not checked (`ayl/cli.py` line 20). Zero or negative values were not tested.
* The voice detector loads through a deprecated `torch.jit.load` (warning in my test run), so a future torch release can break it.

**Fix I would demand.** Fix each and add a test for each.

### 17. Tests prove less than they appear to (Medium)

* The scoring tests and the validation share the simulator's log-normal model (`tests/ayl/test_cit.py` line 10, `experiments/ayl/sim_stream.py` line 23), so they test the code against its own assumptions.
* Thresholds are loose: false alarms below 0.10 on 120 sessions (`tests/ayl/test_cit.py` line 38). The null check in `tests/ayl/test_lie_study.py` line 36 passes if either the interval contains 0.5 or the AUROC is within 0.2 of it.
* No fixture contains a real spoken "no". The measurement tests use synthetic vowels (`tests/ayl/test_measure.py`).
* Tests import research scripts through `sys.path` (`tests/ayl/test_live.py` line 9, `tests/ayl/test_measure.py` line 7 of that file), so the package's tests depend on files outside the package.
* No test covers the 3 s truncation, the noise check on short answers, a mistyped choice, the missing extra, or a consent step (there is none).

**Fix I would demand.** Add the tests listed, a small set of consented real "no" recordings as fixtures, and tighter thresholds with stated tolerances.

### 18. A "final model" built on identifiable court defendants (Medium)

**Evidence.** The court set "shows real, identifiable people and has no speaker IDs" (`research/ayl/voice-design.md` line 85). Its labels come from verdicts (`research/ayl/model-prereg.md` line 29). The amendment plans to refit the chosen model "on all 121 clips" and send it to the maintainer (`research/ayl/model-prereg.md` lines 257 to 258). The dataset's licence terms are not quoted in any file read.

**Why it matters.** Weights fitted to 121 clips of named trials can carry information about those people. A "deception" model trained on verdict labels of real defendants is the kind of artefact that gets passed around without its caveats.

**Fix I would demand.** Quote the dataset's licence, commit to never distributing weights trained on it, and keep any such model out of the package.

### 19. Small samples quoted as if conclusive (Low)

* "no effect in 0 of 15" sessions (`docs-src/ayl.md` line 75, `runner.json`). With 15 sessions, 0 false alarms is consistent with a true rate of up to about 20 percent (my arithmetic, the rule of three, 3 / 15).
* "18 of 20 found, no false alarm in 20" filled pauses (`docs-src/ayl.md` line 67), on synthetic vowels.
* "a median error of 5 to 6 cents on vowels of known pitch" (line 66), on synthetic vowels, which have none of the creak and pitch breaks of a real short "no".

**Fix I would demand.** State the interval next to each count, and repeat the checks on real speech.

### 20. Packaging and naming (Low)

* The distribution is labelled "Development Status :: 5 - Production/Stable" (`pyproject.toml` line 28) and versioned 1.0.0 (line 7), while it ships `ayl` at `0.1.0.dev0` (`ayl/__init__.py` line 7).
* The package description and keywords speak only of erasure attribution (`pyproject.toml` lines 8 and 26), and the package page source `docs/pypi.md` has no mention of AYL. A user cannot find AYL from the package page.
* A global `ayl` command (`pyproject.toml` line 49) is a short name that other tools may also claim.

## What AYL does better than the market, where the files show it

* **It publishes its failures.** The audit's voice result (0.573 with an interval that includes chance), both failed positive controls (`audit.json`), and the model study's failed primary test (0.454, `lie_study.json`) are all in the repository with intervals. The market review found no vendor that publishes a controlled failure (`research/notes/ayl-market.md` line 88 and line 196).
* **It pre-registers and dates its changes.** Both plans were committed before scoring, with dated departures (`research/ayl/audit-prereg.md` departures section, `research/ayl/model-prereg.md` amendment and departure). Flaw 8 shows the discipline is not complete, but it is far ahead of the closed vendors in the market table.
* **The words cannot carry the label in the card test.** Every answer is "no" (`ayl/live.py` line 173, `ayl/cit.py` lines 3 to 4). The market review shows that word leakage inflates most published results (`research/notes/ayl-market.md` line 192).
* **It compares a person with themselves.** Pitch is in semitones against the session median and loudness is against the session median (`ayl/cit.py` lines 58 to 68). The market review documents tools that use fixed pitch thresholds that would flag most women's voices (`research/notes/ayl-market.md` lines 104 and 194).
* **It is local, and the default path is tested for writes and network.** The runner and the full card test pass a guard against file writes and sockets (`tests/ayl/test_live.py`, 35 tests passed in my run), with the limits stated in flaw 15.
* **It prints the base-rate warning and the alternative explanations in every report**, not only in the docs (`ayl/cit.py` lines 176 to 180).
* **The instrument is accurate on its synthetic tests.** At 20 dB or better, the 95th percentile of within-session onset spread is at most 7.3 ms in every codec condition (`measures__test.json`). That is a real engineering result, limited to the audio it was measured on.
* **Its explanations are tested with planted effects**, which the market review found no competitor doing (`research/notes/ayl-market.md` line 198, `explain.json`), with the limits in flaw 13.

None of these is evidence that AYL detects anything in people. They are reasons to trust that its reports, once there is real data, will be honest about it.

## Appendix: the checks I ran

All on the CPU, with the GPU hidden, on one or two cores.

Test suite, from the repository root:

```sh
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 taskset -c 0-1 nice -n 10 .venv/bin/python -m pytest tests/ayl -q -p no:cacheprovider
```

Result: 35 passed, 4 warnings, 67.18 s. One warning is the deprecated `torch.jit.load` used by the voice detector.

Check A, late answers. A 0.4 s synthetic vowel from `experiments/ayl/synth.py` was placed at a known latency in a window of 0.3 s before and 3.0 s after the question, with pink noise at 30 dB, and measured with `ayl.measure.measure_answer` and `ayl.cit.from_answer`:

```python
import sys
sys.path.insert(0, "experiments/ayl")
sys.path.insert(0, ".")
import numpy as np
import synth
from ayl import cit
from ayl.measure import measure_answer

SR = 16000
for lat in (2.0, 2.6, 2.8, 2.9, 3.1):
    rng = np.random.default_rng(1)
    v = synth.vowel(150.0, 0.4, SR)
    x = synth.place([(0.3 + lat, v)], 0.3 + 3.0, SR, 30, rng)
    a = measure_answer(x, SR, 0.3)
    print(lat, a.latency, a.duration, cit.from_answer("ace", a).excluded)
```

Output: at 2.0 s, latency 2.002 and length 0.401. At 2.6 s, 2.602 and 0.398. At 2.8 s, 2.802 and 0.198. At 2.9 s, 2.902 and 0.098. No exclusion in any of them. At 3.1 s the generator cannot place the vowel in the window, which is the point: such an answer is never captured.

Check B, the noise estimate. Synthetic vowels of 0.2, 0.3, 0.4 and 0.6 s at a true 30 dB, placed 0.8 s after the question in a 3.3 s window, passed to `ayl.live.snr_check` the way `run_session` does (first 0.25 s as background, everything after 0.3 s as speech):

```python
for dur in (0.2, 0.3, 0.4, 0.6):
    rng = np.random.default_rng(0)
    v = synth.vowel(150.0, dur, SR)
    x = synth.place([(1.1, v)], 3.3, SR, 30, rng)
    print(dur, live.snr_check(x[: int(0.25 * SR)], x[int(0.3 * SR) :]))
```

Output: 3.6, 5.6, 29.9 and 30.7 dB.
