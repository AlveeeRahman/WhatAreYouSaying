# Comparing repeated short utterances as trajectories in a speech model's embedding space: methods, invariances, calibrated tests and libraries

Scope: one person says the same word 20 to 100 times. Each rendition becomes a path through a speech model's embedding space, which usually has 768 or 1024 dimensions. The question is whether the renditions given to one item (the "probe") differ from renditions given to matched items (the "irrelevant" ones), and where along the word any difference sits.

Labels used below:
- **[V: ...]** means verified at a primary source this session. The bracket says what was read: an abstract, a passage, a LICENSE file, GitHub API metadata or PyPI metadata.
- **[U: ...]** means unverified, with the reason. Usually it is background knowledge that was not re-read this session.
- Library licences, last-push dates and archive status come from the GitHub REST API (`gh api repos/<owner>/<repo>`), read on 2026-12-30. Release dates come from the PyPI JSON API on the same day.

---

## Which methods give a calibrated test (known false-positive rate) for "probe renditions differ from irrelevant renditions" with 20 to 30 renditions per item?

### Takeaway
The false-positive rate comes from the permutation procedure, not from the distance or feature you choose. Pick any trajectory statistic: MMD with a signature kernel or a DTW-based kernel, a Wasserstein distance between sets, a difference in fitted dynamics, or a signature-feature classifier score. If its null distribution comes from permuting the probe and irrelevant labels across renditions, the test has an exact level at any sample size, provided the renditions are exchangeable under the null. With 20 to 30 renditions per item, the limit is power, not calibration. The sig-MMD literature reports missed differences (type II errors) in limited-data settings.

### Cited Findings

**Permutation tests: where exactness comes from**
- Permutation should be treated as "generating an exact discrete null distribution". P-values computed by the common shortcut are "understated by about 1/m, where m is the number of permutations". The authors give a computation for exact p-values when permutations are drawn at random, "valid for any number of permutations and samples"., [Phipson & Smyth, arXiv 1603.05766](https://arxiv.org/abs/1603.05766) [V: abstract]. The usual formula p = (b+1)/(m+1), where b is the number of permuted statistics at least as extreme as the observed one, is from the paper body. [U: body not read]
- Tests that use a limited number of random permutations can still be exact. Hemerik & Goeman give a proof that treats the test as a "conditional Monte Carlo test". They also extend the result to multiple-testing procedures based on random permutations., [Hemerik & Goeman, "Exact testing with random permutations", arXiv 1411.7565](https://arxiv.org/abs/1411.7565) [V: abstract]
- Permutation methods "are not assumption-free but require the exchangeability of the test statistics under the null hypothesis"., [Andreella et al. 2023, Stat Med, doi 10.1002/sim.9725](https://doi.org/10.1002/sim.9725) [V: passage from full text in the Firecrawl research index]
- Parametric false-positive control can fail badly where permutation does not. In 2 million null fMRI analyses, parametric cluster-wise inference with a cluster-defining threshold of p = 0.01 gave family-wise error rates "up to 60%" at a nominal 5%. "The non-parametric permutation test ... is found to produce valid results for voxel as well as cluster wise inference"., [Eklund, Nichols & Knutsson, arXiv 1511.01863 (PNAS 2016)](https://arxiv.org/abs/1511.01863) [V: abstract]
- Number of distinct ways to split the renditions into two groups: C(40,20) = 137,846,528,820 for 20 vs 20; C(50,25) ≈ 1.26 × 10^14 for 25 vs 25; C(60,30) ≈ 1.18 × 10^17 for 30 vs 30. [Computed with exact arithmetic. This is not a sourced claim.] The full set cannot be enumerated, so random permutations with the exact-p-value correction above are used. The smallest possible p-value with m random permutations is 1/(m+1). [U: follows from the (b+1)/(m+1) formula, which was not read in the body]

**Kernel two-sample tests (MMD) on sets of trajectories**
- Gretton et al.'s kernel two-sample test (JMLR 2012) defines MMD and gives permutation and asymptotic null distributions. [U: background knowledge, paper not re-read this session.] A related earlier MMD paper is [Borgwardt et al. 2006, Bioinformatics](https://doi.org/10.1093/bioinformatics/btl242). [V: abstract fragment says the test rests on "at least one function having different expectation on the two distributions"]
- The quadratic-time MMD statistic "requires evaluating Θ(N²) kernel pairs where N is the pooled sample size". With N = 40 to 60 renditions, that is 1,600 to 3,600 trajectory-kernel evaluations per test. The arithmetic is mine. The kernel matrix is computed once and reused across permutations. [U: standard practice], [Choi, Pandey & Sarkar, arXiv 2612.05470](https://arxiv.org/abs/2612.05470) [V: abstract]
- **Signature MMD (sig-MMD)**: Chevyrev & Oberhauser build "a metric of maximum mean discrepancy type for laws of stochastic processes". It "can be kernelized using the signature kernel", and they give "a non-parametric two-sample hypothesis test for laws of stochastic processes"., [arXiv 1810.10971 (JMLR 2022)](https://arxiv.org/abs/1810.10971) [V: abstract]
- **Small-sample warning for sig-MMD**: Alden, Horvath & Issa (2025) "present examples that can lead to Type 2 errors in the hypothesis test, falsely indicating that samples have been drawn from the same underlying process (which generally occurs in a limited data setting)". They also give mitigation techniques., [arXiv 2506.01718](https://arxiv.org/abs/2506.01718) [V: abstract. The specific sample sizes and mitigations are in the body. U: not read]
- A filtration-sensitive higher-order MMD test "is able to pick up information that gets missed by the standard MMD test"., [Salvi et al., arXiv 2109.03582](https://arxiv.org/abs/2109.03582) [V: abstract]
- MMD on non-stationary processes: if each realisation is a time series "measured on the same temporal grid", it can be treated as an i.i.d. draw from a multivariate distribution and given to MMD. Kernels are chosen "by maximising the estimated test power"., [Laumann, von Kügelgen & Barahona, arXiv 2010.00271](https://arxiv.org/abs/2010.00271) [V: abstract]. Choosing the kernel by maximising power needs a data split, or the false-positive rate is lost. [U: standard in the kernel-selection literature, not read here]
- Unequal group sizes: a 2026 paper extends MMD theory to unequal sample sizes, so that no data has to be discarded., [Wei, Jalali & Sutherland, arXiv 2512.13997](https://arxiv.org/abs/2512.13997) [V: abstract]
- **Precedent from animal vocalisations**: Goffinet et al. (eLife 2021) used MMD "between the distributions of latent syllable encodings for each pair of recording sessions". Latent means were "treated as independent and identically distributed draws". The kernel width was "the median distance between points in the aggregate sample", or 25% of it for tutor and pupil comparisons. The study used 20 recordings per mouse strain and "36 individuals, 118 recording sessions, and 156,180 total syllables"., [Goffinet et al., eLife 10.7554/eLife.67855, PMC8213406](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/) [V: passages read via WebFetch from the first 100,000 of 224,000 characters]. The part read **describes no permutation test or other significance calibration**. MMD was used as a distance for embedding and visualisation. [V: as far as the fetched text goes. The rest of the text was not read]

**Optimal transport between trajectory sets**
- Ramdas, García Trillos & Cuturi link the Wasserstein distance to univariate tests (Kolmogorov–Smirnov, PP/QQ plots) and to multivariate energy-statistic and kernel MMD tests, partly through a "smoothed" Wasserstein distance., [arXiv 1509.02237](https://arxiv.org/abs/1509.02237) [V: abstract]. In practice: compute a renditions-by-renditions cost matrix (for example a DTW or signature-kernel distance), take the OT cost between the two groups, and calibrate it by permutation. [U: my design, not taken from a source]

**Dynamical-systems fits with parameter comparison**
- Dynamical Similarity Analysis (DSA) fits "a high-dimensional linear system that accurately captures core features of the original nonlinear dynamics". It then compares systems with "a novel extension of Procrustes Analysis that accounts for how vector fields change under orthogonal transformation". It separates systems by their dynamics where purely geometric methods fail., [Ostrow et al., NeurIPS 2023, arXiv 2306.10168](https://arxiv.org/abs/2306.10168) [V: abstract]
- InputDSA extends DSA to systems driven by inputs (DMD with control, through subspace identification)., [Huang et al., arXiv 2510.25943](https://arxiv.org/abs/2510.25943) [V: abstract]
- One benchmark reports that DSA "is more noise robust ... than prior metrics (Procrustes, CKA)"., [Guilhot et al., arXiv 2410.24070](https://arxiv.org/abs/2410.24070) [V: abstract]
- DSA gives a distance, not a p-value. Using it as a test requires a permutation null over labels. [U: inference]

**Change-point detection (detecting a shift inside one stream)**
- Bayesian online changepoint detection gives "an online algorithm for exact inference of the most recent changepoint". It computes the posterior distribution of the "run" length (the time since the last changepoint) by message passing., [Adams & MacKay, arXiv 0710.3742](https://arxiv.org/abs/0710.3742) [V: abstract]. It gives posterior probabilities, not a frequentist false-positive rate. [U: inference]
- Kernel change-point detection with a penalty for the number of changes comes with a non-asymptotic oracle inequality. It "can detect changes in the whole distribution of data, even when the mean and variance are constant"., [Arlot, Celisse & Harchaoui, arXiv 1202.3878 (JMLR 2019)](https://arxiv.org/abs/1202.3878) [V: abstract]
- With a characteristic kernel and a well-chosen penalty constant, KCP recovers the correct number of change-points with high probability and locates them "at the optimal rate"., [Garreau & Arlot, arXiv 1612.04740](https://arxiv.org/abs/1612.04740) [V: abstract]
- The ruptures review organises offline change-point methods into cost function, search method and constraint, and implements them in the ruptures package., [Truong, Oudre & Vayatis, arXiv 1801.00718](https://arxiv.org/abs/1801.00718) [V: abstract]
- PELT finds the optimal segmentation at a cost "linear in the number of observations" under mild conditions., [Killick, Fearnhead & Eckley, arXiv 1101.1438](https://arxiv.org/abs/1101.1438) [V: abstract]

### Method catalogue (what each measures, invariances, sample needs, cost, libraries, use on vocalisations)

| Method | What it measures | Timing and shape invariances | Samples needed | Cost | Python libraries (licence) | Use on speech or animal vocalisations |
|---|---|---|---|---|---|---|
| DTW | Smallest alignment cost between two sequences | Robust "to shifts or dilatations across the time dimension" [V: Cuturi & Blondel abstract]. Not invariant to translation in feature space | Pairwise, so works for any n. A test needs a permutation null | Quadratic time, linear space [V: Cuturi & Blondel abstract] | tslearn (BSD-2, v0.11.0 on 2026-12-14), dtaidistance (Apache-2.0, LICENSE read), aeon and sktime (BSD-3) [V: GitHub API, PyPI] | Classic speech template matching (Sakoe & Chiba 1978) [U: background knowledge] |
| Soft-DTW | Smoothed DTW (soft-minimum over all alignments), differentiable | As DTW. Can be negative and is "not minimized when the time series are equal" [V: Blondel, Mensch & Vert abstract] | As DTW | "Quadratic time/space" for value and gradient [V: arXiv 1703.01541 abstract] | mblondel/soft-dtw (BSD-2), pytorch-softdtw-cuda (MIT), tslearn [V: GitHub API] | Not found this session |
| Soft-DTW divergence | Corrected soft-DTW | Non-negative and zero only for equal series, under ground-cost conditions [V: arXiv 2010.08354 abstract] | As DTW | Three soft-DTW calls per pair [U: from the definition, not read] | Not checked | Not found |
| Path signature / log-signature | Iterated integrals of the path: a graded summary of its shape | "Reparameterising a path does not change its signature" [V: passage, Wu et al. PMC9671309]. Kernel PDE "only depends on the increments" [V: Salvi et al. abstract], so translation-invariant. Speed and duration are lost unless time is added as a channel [U: standard practice] | Works with moderate data. The Lyons & McLeod survey targets "data sets small enough to remove the possibility of massive machine learning" [V: abstract] | Feature count grows exponentially with depth ("d^n messages") [V: Lyons & McLeod abstract]. At d = 768 this is impractical without projecting to a few dimensions first [U: inference] | iisignature (MIT; last PyPI release 0.24 in 2020-11, repo pushed 2026-12), signatory (Apache-2.0; last PyPI release 2021-07-19, pinned to an old torch, repo last pushed 2024-01), pySigLib (Apache-2.0, pushed 2026-12-29), RoughPy (BSD-3), signax (MIT, JAX), esig (GPL-3.0, copyleft) [V: GitHub API, PyPI] | No direct speech study found this session (gap). Psychiatric mood streams with missing data: 74.8% diagnosis accuracy [V: Wu et al. abstract] |
| Signature kernel (PDE) | Inner product of untruncated signatures, with no explicit features | As signatures | Kernel method, so small n is fine | Same raw complexity as the earlier truncated kernel trick. GPU use "reduces the complexity by a full order of magnitude in the length of the input sequences" [V: arXiv 2006.14794 abstract] | sigkernel (Apache-2.0, pushed 2025-11) [V: GitHub API] | Not found |
| MMD two-sample test | Distance between two distributions of objects (here, trajectories) through a kernel | Inherits the kernel's invariances (signature kernel: reparametrisation; DTW kernel: warping; fixed-grid kernel: none) [U: inference] | Exact level at any n with permutation [V: Phipson & Smyth; Hemerik & Goeman]. Power is low for small n [V: Alden et al. abstract] | Θ(N²) kernel pairs [V: Choi et al. abstract] | hyppo (MIT-0) [V: GitHub API; that it contains MMD and energy tests is U: not read]. alibi-detect is under the **Business Source License**, not an open-source licence [V: LICENSE text]. A hand-written MMD with permutation in NumPy is short [U] | Mouse and zebra finch repertoires in VAE latent space [V: Goffinet et al.] |
| Optimal transport (Wasserstein) between sets | Cost of moving one set of renditions onto the other | Set by the ground cost (DTW cost gives warping invariance) [U: inference] | Permutation-calibrated; small n works but has low power [U] | Exact OT on n ≈ 30 points per side is cheap. The cost matrix dominates [U] | POT (MIT, pushed 2026-12-15) [V: GitHub API] | Not found |
| Functional data analysis (FDA) | Curves as functions; registration (warping) separates timing from amplitude | Registration explicitly separates timing ("phase") from shape ("amplitude") [U: background knowledge] | Pointwise and interval tests by permutation [V: Pini & Vantini; Abramowicz et al. abstracts] | Low after registration [U] | scikit-fda (BSD-3, pushed 2026-11-20) [V: GitHub API]. Its registration module is [U: not read] | Not found |
| Recurrence quantification analysis (RQA) | Recurrence statistics of a delay-embedded phase space (determinism, laminarity and so on) | Reduces timing to recurrence statistics. Not localised [U] | Per-rendition features, then a permutation test [U] | Quadratic in sequence length [U] | PyRQA (Apache 2.0, v8.1.0, from PyPI metadata) [V] | Voice disorders: 91.8% accuracy [V: Little et al. arXiv 0707.0086 abstract]. Speech emotion: fused RQA features improved unweighted accuracy by up to 5.7% (speaker-dependent) and 10.7% (speaker-independent) [V: Tzinis et al. arXiv 1811.04133 abstract]. Sentence-level speech kinematics [V: Jackson et al. 2016, title and abstract fragment] |
| Topological data analysis (persistent homology) | Loops and clusters in the point cloud or delay embedding | Invariant to reparametrisation of the point cloud; drops time order unless it is encoded [U] | Stability theory exists, but statistics on diagrams at n = 20 to 30 is weak [U] | Rips persistence grows steeply with the number of points [U] | ripser.py (MIT, LICENSE read), GUDHI (MIT) [V]. giotto-tda is **AGPL-3.0**, not permissive [V: LICENSE text] | No speech or vocalisation study found this session (gap) |
| Linear dynamical systems, Koopman/DMD, DSA | Fitted dynamics operator; compares how states evolve, not where they sit | DSA is invariant to orthogonal changes of coordinates [V: Ostrow et al. abstract]. Timing is kept through the dynamics [U] | DMD on one short word (tens of frames) is poorly determined; pooling renditions helps [U] | Least squares on a Hankel matrix (cheap) [U] | PyDMD (MIT), DSA (MIT), dynamax (MIT), ssm (MIT), torchdiffeq (MIT) [V: GitHub API] | Songbird neural latents (not audio): state-space models of RA and HVC [V: Tostado-Marcos et al. 2026 abstract fragment] |
| Neural ODEs | Learned continuous vector field | Keeps timing | Needs far more data than 20 to 30 short words, so overfitting is the risk [U: inference] | GPU training | torchdiffeq (MIT) [V] | Not found |
| Change-point detection (BOCPD, KCP, PELT) | Where the distribution of a single stream changes | Keeps timing (output is a location) | One stream. False-positive control is set by the penalty, not exact [U] | PELT is linear under conditions [V: Killick et al.]. KCP with dynamic programming is quadratic [U] | ruptures (BSD-2, v1.1.10 on 2025-11-27), bocd (BSD-3, last push 2023) [V: GitHub API, PyPI] | Not found for vocal embeddings |

**Precedents for latent trajectories of animal vocalisations** (related to the "birdsong in embedding space" idea):
- Sainburg, Thielk & Gentner project vocalisations of many species into low-dimensional latent spaces for visualisation, characterisation and generation., [PLOS Comp Biol, PMC7591061](https://doi.org/10.1371/journal.pcbi.1008228) [V: abstract fragment]
- Goffinet et al.'s "shotgun VAE" computes MMD "between pupil and tutor shotgun VAE latents indexed by continuous-valued time-in-motif". "Song copying is captured by the extent to which pupil and tutor strands co-localize.", [PMC8213406](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/) [V: passage]
- The chatter library "represents vocal sequences as trajectories in high-dimensional latent space". It has been tested on birds, bats, whales and primates., [Youngblood, arXiv 2512.17935](https://arxiv.org/abs/2512.17935) [V: abstract]
- Gerbil families: 583,237 vocalisations encoded by a VAE into a "32-D set of latent features" and clustered with a GMM., [Peterson et al., eLife 89892, PMC11649239](https://doi.org/10.7554/eLife.89892) [V: abstract and passage]
- "Trajectory variance" in zebra finches is an age-conditioned displacement model in autoencoder latent space. It separated learned syllables from innate calls with Cohen's d = 0.29 to 0.57 and AUC = 0.58 to 0.67 (Interspeech 2026)., [Lee, arXiv 2607.03496](https://arxiv.org/abs/2607.03496) [V: abstract]

### Inferences
- With 20 to 30 renditions per item, any of these statistics gives a test with exact level if it is calibrated by label permutation. The procedure must be fixed in advance: projection dimension, kernel, bandwidth (the median heuristic on the pooled sample is label-free and safe), signature depth, and the alignment reference. Choosing any of these by looking at which settings separate probe from irrelevant breaks the level unless a held-out split is used.
- **Exchangeability is the weak point**, not sample size. Renditions are recorded in sequence, so fatigue, drift, warm-up and microphone changes make early and late renditions differ. If probe renditions cluster in time, a permutation test will "detect" drift. Two remedies: randomise and interleave item order at recording time, so the test is valid by randomisation; or restrict permutations to swaps within time blocks.
- To combine several statistics (for example sig-MMD, DTW-OT and a timing test), use a max-statistic permutation, taking the maximum standardised statistic for each permutation. This controls the family-wise error rate in one step instead of using Bonferroni.
- Power at n = 20 to 30 will be low for subtle effects. Reducing 768 or 1024 dimensions to a few principal components (fitted label-blind on all renditions) before signatures or DMD is close to mandatory.
- Pooling evidence across several probe and irrelevant item pairs for the same speaker will gain more power than more elaborate statistics.
- Goffinet et al. and the other animal-vocalisation work use MMD and latent trajectories descriptively. None of the papers read reports a calibrated within-individual test, so the permutation-calibrated framing here would be a new application, not an established one.

### Gaps
- The minimum sample sizes and effect sizes at which sig-MMD keeps useful power were not read (Alden et al. body not read).
- The Gretton et al. 2012 JMLR paper was not re-read this session. Its contents above are from background knowledge.
- No published use of signatures, signature kernels or sig-MMD on speech-model embeddings was found in this session's searches.
- No study was found applying persistent homology to speech or animal vocalisation trajectories.

---

## Which methods are invariant to timing changes, and which deliberately keep timing (since latency and duration are part of the signal)?

### Takeaway
The methods split three ways:
- **Timing-invariant:** DTW and soft-DTW (by alignment), signatures and signature kernels (reparametrisation-invariant by construction), and TDA on point clouds.
- **Timing-preserving:** fixed-grid MMD, FDA without registration, change-point detection, and dynamics fits.
- **Separable:** FDA registration and DTW warping paths can split timing ("phase") from shape ("amplitude"). Timing can then be tested as its own signal.

A practical design does both: it tests shape after warping, and it tests the warping function itself (latency, duration, local tempo) as a separate statistic.

### Cited Findings
- DTW "is robust to shifts or dilatations across the time dimension" and can compare series "of variable size"., [Cuturi & Blondel, arXiv 1703.01541](https://arxiv.org/abs/1703.01541) [V: abstract]
- Plain DTW "is not differentiable everywhere and is known to lead to bad local optima when used as a 'loss'". Soft-DTW "can be negative and it is not minimized when the time series are equal". The soft-DTW divergence fixes this., [Blondel, Mensch & Vert, arXiv 2010.08354](https://arxiv.org/abs/2010.08354) [V: abstract]
- DILATE separates "shape" (soft-DTW) from "temporal" (Temporal Distortion Index) terms. Both are differentiable and give PSD kernels. This is a published example of scoring timing distortion separately from shape., [Le Guen & Thome, arXiv 2104.04610](https://arxiv.org/abs/2104.04610) [V: abstract]
- Continuous-DTW parametrises the warping function itself. FastCDTW gives gradients "with respect to the warping function"., [Houedry et al., arXiv 2610.13129](https://arxiv.org/abs/2610.13129) [V: abstract]
- A signature is unchanged when the path is reparametrised. Signature features therefore "remain the same regardless of different sampling rates"., [Wu et al., PLOS ONE 2022, PMC9671309](https://doi.org/10.1371/journal.pone.0276821) [V: passage]
- The signature-kernel Goursat PDE "only depends on the increments of the input sequences"., [Salvi et al., arXiv 2006.14794](https://arxiv.org/abs/2006.14794) [V: abstract]. Translation invariance is also listed for Deep Signature., [Qin et al., arXiv 2410.02847](https://arxiv.org/abs/2410.02847) [V: abstract]
- To keep speed and duration in signatures, add time as an extra channel ("time augmentation"). The lead-lag transform captures quadratic variation. Both are part of the generalised signature method., [Morrill et al., arXiv 2006.00873](https://arxiv.org/abs/2006.00873) [V: the abstract says it unifies "variations on the signature method". The specific augmentations are U: body not read. The primer by Chevyrev & Kormilitzin, arXiv 1603.03788, also covers them; U: body not read]
- Fixed-grid MMD treats each realisation as a vector on "the same temporal grid". It keeps absolute timing and is not warping-invariant., [Laumann et al., arXiv 2010.00271](https://arxiv.org/abs/2010.00271) [V: abstract]
- The higher-order "filtration" MMD captures "the flow of information carried by the process through time", which the standard sig-MMD misses. This makes it sensitive to the order of events as well as the shape., [Salvi et al., arXiv 2109.03582](https://arxiv.org/abs/2109.03582) [V: abstract]
- Goffinet et al. mention "warping each in time to account for well-documented differences in rhythm and tempo" for song motifs., [PMC8213406](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/) [V: passage. The exact warping method was in an unread part of the text]
- DSA compares the temporal structure of dynamics and ignores spatial geometry under orthogonal transforms., [Ostrow et al., arXiv 2306.10168](https://arxiv.org/abs/2306.10168) [V: abstract]

### Inferences
- In a deception setting, latency to onset and word duration are probably among the strongest within-person cues. A fully timing-invariant method such as signatures or DTW distance alone would throw that information away.
- A recommended split:
  1. Test timing directly with a permutation test on the onset latency, the duration and the DTW warping path against the speaker's median template.
  2. Test shape after warping with sig-MMD or a DTW-kernel MMD.
  3. Combine the two with a max-statistic permutation.
- Signatures with a time channel are a middle option. They are invariant to the sampling rate but sensitive to elapsed time.

### Gaps
- No study was found that compares timing-invariant and timing-preserving trajectory tests on repeated renditions from one speaker.

---

## How can a deviation be localised in time, so an explanation can say where along the word the trajectory diverged?

### Takeaway
Four routes have published support:
1. Align all renditions to a reference with DTW, then test pointwise along the aligned time axis. Correct for testing many points with interval-wise testing (Pini & Vantini) or a cluster-based permutation test. Both control the family-wise error rate over regions of the time axis.
2. Compute MMD indexed by time-in-word, as Goffinet et al. did with their shotgun VAE.
3. Use sliding-window signatures or log-signatures.
4. Run change-point detection on the per-frame distance from the speaker's own baseline.

Only the first route gives "this stretch differs" with a stated false-positive rate.

### Cited Findings
- The Interval Testing Procedure gives "interval-wise control of the family wise error rate", designed for functional data., [Pini & Vantini, Biometrics 2016, doi 10.1111/biom.12476](https://doi.org/10.1111/biom.12476) [V: abstract]
- A unified framework adjusts pointwise p-values "for providing control of the familywise error rate (FWER) over a family of subsets of the domain". It also proposes "thresholdwise testing", where that family of subsets is built from the data., [Abramowicz et al., Biometrics 2023, doi 10.1111/biom.13669](https://doi.org/10.1111/biom.13669) [V: abstract and passage]
- The interval-wise approach outputs "an adjusted p-value function that controls for type I errors" and uses permutation tests. It has been extended to manifold domains., [Olsen, Pini & Vantini, arXiv 2306.07738](https://arxiv.org/abs/2306.07738) [V: abstract]
- Cluster-wise permutation inference stays valid where parametric cluster inference does not (see the Eklund et al. finding in the first section)., [arXiv 1511.01863](https://arxiv.org/abs/1511.01863) [V: abstract]
- Cluster-based permutation tests on time series (Maris & Oostenveld, J Neurosci Methods 2007) are the standard for EEG and MEG. MNE-Python implements them. [U: background knowledge, paper not read.] MNE-Python is BSD-3 and was pushed 2026-12-30. [V: GitHub API]
- Permutation-based true-discovery bounds give "lower bounds for the number of true discoveries in any selected subset", "simultaneously valid with high confidence", even when the cluster was "chosen in a data-driven way"., [Andreella et al. 2023, doi 10.1002/sim.9725](https://doi.org/10.1002/sim.9725) [V: abstract]. This avoids the "spatial specificity paradox": a significant cluster does not mean every point inside it differs.
- Time-in-motif MMD in birdsong: "The dark bands near the diagonal indicate well-copied stretches of song"., [Goffinet et al., PMC8213406](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/) [V: passage]. This is a direct precedent for a "where along the song" map built from latent embeddings.
- Kernel change-point detection locates changes "at the optimal rate" and detects changes in the whole distribution., [Garreau & Arlot, arXiv 1612.04740](https://arxiv.org/abs/1612.04740); [Arlot et al., arXiv 1202.3878](https://arxiv.org/abs/1202.3878) [V: abstracts]
- BOCPD gives a run-length posterior online, which is a probability for when the latest change happened., [Adams & MacKay, arXiv 0710.3742](https://arxiv.org/abs/0710.3742) [V: abstract]
- A DTW alignment is a set of matched frame pairs. Uncertainty-DTW models a per-frame variance along the path., [Wang & Koniusz, arXiv 2211.00005](https://arxiv.org/abs/2211.00005) [V: abstract]. This gives a natural per-frame residual to test.

### Inferences
- A concrete localisation pipeline:
  1. Fit a label-blind PCA to all renditions.
  2. Build a soft-DTW barycentre of the irrelevant renditions as the reference. tslearn provides soft-DTW barycentres. [U: feature not read in the docs this session]
  3. Warp every rendition onto that reference.
  4. At each reference frame, compute a two-group statistic: a per-frame energy distance, or a t-statistic on the per-frame residual norm.
  5. Run interval-wise testing or a cluster-mass permutation, shuffling the item labels.
  6. Report the significant stretch, plus the warping path itself (for example, "the first syllable was 80 ms later").
- The reference template must be built without the probe labels, or with leave-one-out. Otherwise the alignment absorbs part of the effect.
- Sliding-window log-signatures (for example 5-frame windows) give interpretable local features: a level-1 term is the displacement and a level-2 term is the signed area, or rotation. But each window needs its own multiple-testing correction.
- Change-point detection on one rendition finds within-word changes, but its output is not a calibrated two-group test. It is best used for explanations ("the path left the baseline region at frame k"), not as the evidence.

### Gaps
- No paper was found that applies interval-wise testing or cluster permutation to DTW-aligned embedding trajectories of speech. The pipeline above is assembled from parts.
- How DTW alignment affects the validity of pointwise tests afterwards (the alignment depends on the data) was not established from any source.

---

## Which open-source implementations are mature and permissively licensed (for example iisignature, signatory, sigkernel, tslearn, POT, ruptures, giotto-tda)?

### Takeaway
Most of the stack is MIT, BSD or Apache and actively maintained. Two libraries on the suggested list need care:
- **giotto-tda is AGPL-3.0**, so use ripser.py or GUDHI (both MIT) instead.
- **signatory is effectively unmaintained**: its last PyPI release was July 2021, pinned to an old PyTorch. Use pySigLib, iisignature, RoughPy or signax for signatures.

Also, alibi-detect (a common MMD drift tool) is under the Business Source License, so avoid it in a public open-source tool. esig is GPL-3.0.

### Cited Findings
All rows come from the GitHub REST API on 2026-12-30 unless marked otherwise. Licence, last push and stars are reported as of that date.

| Library | Purpose | Licence | Last push | Stars | Notes |
|---|---|---|---|---|---|
| bottler/iisignature | signatures, log-signatures | MIT | 2026-12-01 | 128 | Last PyPI release 0.24 on 2020-11-23 [V: PyPI]. Paper: "efficient calculation of iterated-integral signatures and log signatures" [V: arXiv 1802.08252 abstract] |
| patrick-kidger/signatory | GPU and differentiable signatures | Apache-2.0 | 2024-01-11 | 317 | Last PyPI release 1.2.6.1.9.0 on 2021-07-19 [V: PyPI]. "First GPU-capable library for these operations"; "The license is Apache-2.0" [V: arXiv 2001.00706 abstract]. Its version string ties it to an old PyTorch [U: from the version number] |
| crispitagorico/sigkernel | PDE signature kernel, sig-MMD | Apache-2.0 | 2025-11-04 | 66 | Repo of the Goursat-PDE method [V: arXiv 2006.14794] |
| daniil-shmelev/pySigLib | signatures and signature kernels | Apache-2.0 | 2026-12-29 | 28 | Active but young (few stars) |
| datasig-ac-uk/RoughPy | rough-path toolkit | BSD-3-Clause | 2026-07-01 | 59 | |
| anh-tong/signax | signatures in JAX | MIT | 2026-05-14 | 40 | |
| datasig-ac-uk/esig | signatures | GPL-3.0 | 2024-12-17 | 56 | Copyleft |
| tslearn-team/tslearn | DTW, soft-DTW, barycentres | BSD-2-Clause | 2026-12-22 | 3,211 | v0.11.0 on 2026-12-14 [V: PyPI] |
| mblondel/soft-dtw | reference soft-DTW | BSD-2-Clause | 2024-06-19 | 600 | |
| Maghoumi/pytorch-softdtw-cuda | GPU soft-DTW | MIT | 2024-04-03 | 732 | |
| wannesm/dtaidistance | fast DTW in C | Apache-2.0 | 2026-10-07 | 1,248 | The API reports "NOASSERTION"; the LICENSE file reads Apache 2.0 [V: LICENSE text] |
| PythonOT/POT | optimal transport | MIT | 2026-12-15 | 2,881 | |
| deepcharles/ruptures | offline change points (including KernelCPD and PELT) | BSD-2-Clause | 2026-12-22 | 2,153 | v1.1.10 on 2025-11-27 [V: PyPI]. Package described in [arXiv 1801.00718](https://arxiv.org/abs/1801.00718) [V: abstract] |
| gwgundersen/bocd | Bayesian online change points | BSD-3-Clause | 2023-09-03 | 113 | Small and stale |
| giotto-ai/giotto-tda | TDA | **AGPL-3.0** | 2024-06-18 | 1,012 | LICENSE reads "GNU Affero General Public License" and offers a commercial licence on request [V: LICENSE text]. Not permissive, and recently inactive |
| scikit-tda/ripser.py | persistent homology | MIT | 2026-12-30 | 351 | The API reports "NOASSERTION"; the LICENSE file reads MIT [V: LICENSE text] |
| GUDHI/gudhi-devel | TDA | MIT | 2026-12-18 | 336 | |
| GAA-UAM/scikit-fda | functional data analysis | BSD-3-Clause | 2026-11-20 | 361 | |
| PyDMD/PyDMD | DMD and Koopman | MIT | 2026-10-03 | 1,277 | |
| mitchellostrow/DSA | dynamical similarity analysis | MIT | 2026-12-01 | 110 | |
| probml/dynamax | state-space models in JAX | MIT | 2026-11-01 | 1,033 | |
| lindermanlab/ssm | switching LDS and HMMs | MIT | 2025-05-09 | 734 | |
| rtqichen/torchdiffeq | neural ODEs | MIT | 2025-04-04 | 6,520 | |
| mne-tools/mne-python | cluster permutation tests | BSD-3-Clause | 2026-12-30 | 3,659 | |
| neurodata/hyppo | multivariate independence and two-sample tests | MIT-0 | 2026-12-22 | 257 | |
| SeldonIO/alibi-detect | drift detection (MMD) | **Business Source License** | 2025-12-11 | 2,558 | LICENSE names "Licensor: Seldon Technologies Limited" [V: LICENSE text]. Not open-source permissive |
| PyRQA | recurrence quantification | Apache 2.0 | n/a | n/a | Version 8.1.0 [V: PyPI metadata] |
| sktime/sktime and aeon-toolkit/aeon | time-series toolboxes (DTW distances and more) | BSD-3-Clause | 2026-12-28 / 2026-12-30 | 10,178 / 1,512 | |
| johannfaouzi/pyts | time-series classification and DTW | BSD-3-Clause | 2026-12-29 | 1,885 | |

### Inferences
- A permissive, maintained stack for a public tool:
  - tslearn for DTW, soft-DTW and barycentres
  - iisignature, or pySigLib or sigkernel, for signatures and the signature kernel
  - POT for optimal transport
  - ruptures for change points
  - scikit-fda for registration and functional statistics
  - MNE-Python (or a short custom implementation) for cluster permutation
  - PyDMD or DSA for dynamics
  - ripser.py or GUDHI for TDA
  - a hand-written permutation-MMD
- Every item in this stack is MIT, BSD or Apache.
- Avoid giotto-tda (AGPL), esig (GPL) and alibi-detect (BSL) in a tool meant for wide reuse.
- signatory still works with old PyTorch builds, but depending on it in new code is risky.

### Gaps
- The exact APIs (for example whether sigkernel includes a ready-made sig-MMD permutation test, or tslearn's barycentre options) were not read in the documentation this session.
- Licence compatibility of transitive dependencies was not checked.
- Star counts are a weak proxy for maturity. Test suites and release cadence were not examined, except where PyPI dates are given.
