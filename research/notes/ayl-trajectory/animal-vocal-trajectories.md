# Animal vocalisations as trajectories in low-dimensional latent spaces

Labels used on every claim:
- **[V: ...]** verified at primary source, with what was read in brackets.
- **[U: ...]** unverified, with the reason.

Research date: 2026-12-30. Roughly 17 tool calls. The two main papers (Sainburg et al. 2020; Goffinet et al. 2021) were read in full text or in long full-text passages. The others were mostly read at abstract level, as marked.

## 1. Which papers or demos show song as a continuous trajectory in 2D or 3D, and with which method?

### Takeaway
Two papers are the core sources for song as a moving path through a latent space. Sainburg, Thielk and Gentner (2020) project sliding spectrogram windows with UMAP into 2D. Goffinet et al. (2021) use a "shotgun VAE" on random fixed-length windows, project to 2D with UMAP, and publish videos in which a **moving star** traces the song through the space while the audio plays. That video is the most likely match for the remembered "bird song as a moving point" showcase. It is 2D, not 3D. The only true 3D, browser-based birdsong trajectory tool found (SoundPlot, 2026) uses three hand-picked acoustic features as axes, not a learned embedding.

### Cited findings

**Sainburg, Thielk and Gentner 2020 (AVGN), PLOS Computational Biology 16(10): e1008228.** The bioRxiv preprint (10.1101/870311) is titled "Latent space visualization, characterization, and generation of diverse vocal communication signals".
- The main method is UMAP, chosen over t-SNE because it keeps more global structure and runs faster. Most projections are 2D. PCA, MDS, t-SNE and ISOMAP are discussed as alternatives. HDBSCAN is used for clustering. [V: PLOS full text, chars 0–100k], [PLOS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008228)
- Vocalisations are treated as continuous paths by projecting **rolling spectrogram windows** into 2D UMAP, with PCA for comparison:
  - Bengalese finch: one bout, with 1 ms, 20 ms and 100 ms windows.
  - European starling: 200 ms windows, 56 bouts from one male.
  - Mouse USVs: 5 ms and 20 ms windows, one recording of 1,590 USVs over 205 s.
  - Human speech: 4 ms windows.
  [V: PLOS full text], [PLOS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008228)
- Figure 1 contains a 3D illustration. The caption says it is "for visualization only" and that its spectrograms do not correspond to the plotted points. This 3D figure is a possible source of the "3D" memory. [V: PLOS full text, as reported by the page-reading tool], [PLOS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008228)
- No video or animated 3D trajectory is listed in the supplements. The supplements are S1–S6 Figs and S1–S2 Tables. [V: PLOS full text, chars 100k–200k; the last 5k characters were not read], same source
- Code: github.com/timsainb/avgn_paper, plus the noisereduce and vocalization-segmentation repos. Data: Zenodo record 3775893. [V: PLOS full text reference list], [AVGN repo](https://github.com/timsainb/avgn_paper)

**Goffinet, Brudner, Mooney and Pearson 2021 (AVA, "Autoencoded Vocal Analysis"), eLife 10:e67855.**
- A convolutional VAE is trained on syllable spectrograms with a **32-dimensional** latent space. It "converges on a parsimonious representation that makes use of only 5–7 dimensions". For the feature-prediction comparison, the effective latent sizes were 7 for mouse and 5 for zebra finch. The traditional feature sets had 9 (MUPET), 10 (DeepSqueak) and 13 (SAP) dimensions. [V: PMC8213406 full-text passages], [eLife / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/)
- **Shotgun VAE:** the model is trained on fixed-duration windows whose onsets are drawn uniformly at random, so it "likely never encountered the same spectrogram twice". Window length was 120 ms for zebra finch and 200 ms for mouse. The results were qualitatively similar for 60–240 ms (finch) and 100–400 ms (mouse). Each panel shows a UMAP of 100,000 windows. [V: PMC full text], [PMC8213406](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/)
- In the zebra finch UMAP, "song progresses counterclockwise on the right side, while more variable, repeated introductory notes form a loop on the left side." [V: PMC figure 6 caption], same source
- **Videos:**
  - Figure 6-video 1 and video 2 play a recorded song bout (zebra finch) or USVs (mouse; slowed 4× and pitch-shifted down 2× so they are audible) "while the corresponding latent features are visualized by a moving star in a UMAP projection of latent space".
  - Figure 7-video 1 is "an animated version of Figure 7d", which shows tutor and pupil song strands in UMAP.
  - In the indexed text, the video captions for 6a and 6b appear swapped relative to the panels (video 1 says "Figure 6b" but describes mouse USVs). This is an oddity of the source text, not a finding.
  [V: PMC full text], [PMC8213406](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/)
- An interactive mouse USV "atlas" is hosted at pearsonlab.github.io/research.html#mouse_tooltip. Hovering over a point in the UMAP shows its spectrogram. [V: PMC figure supplement caption; the page itself was not opened], [Pearson lab](https://pearsonlab.github.io/research.html#mouse_tooltip)
- UMAP was run with a modified distance matrix "to discourage strands from the same motif rendition from splitting" (Fig 7-figure supplement 1). [V: PMC full text], same source

**Kollmorgen, Hahnloser and Mante 2020, Nature 577:526–530.**
- Each rendition is a 68 ms spectrogram segment aligned to syllable onset and treated as a high-dimensional vector. The method uses each rendition's K nearest neighbours in the original space (K = 600 in the main figure). t-SNE is used **only for display**, because t-SNE neighbours are not always true neighbours in the full space.
- A "behavioural trajectory" is built by MDS on mixing-based dissimilarities. The 10-dimensional version has stress 0.016, and 4 dimensions hold 81% of its variance.
[V: PMC7610670 full text, via the page-reading tool], [PMC7610670](https://pmc.ncbi.nlm.nih.gov/articles/PMC7610670)

**Brudner, Pearson and Mooney 2023, PLOS Computational Biology 19(5): e1011051.** The same VAE architecture as Goffinet et al. (32-dimensional latent) is used to model the time-evolving distributions of juvenile zebra finch syllables. [V: full-text passage in the Firecrawl index plus the abstract], [PMC10150982](https://pmc.ncbi.nlm.nih.gov/articles/PMC10150982)

**SoundPlot (Mehdi, Adeel and Larik, arXiv 2601.12752, January 2026).**
- A browser-based Three.js tool that maps birdsong frames to 3D: X = spectral centroid, Y = spectral bandwidth, Z = pitch (f0).
- Frames are drawn as spheres connected by lines, and the current point glows during playback.
- PCA (13 MFCCs reduced to 2D) appears only in a separate analysis figure.
- Evaluated on only N = 10 samples (mean mel correlation 0.929, minimum 0.87). There is no user study and no comparison with other tools.
- MIT licence.
[V: arXiv HTML], [arXiv 2601.12752](https://arxiv.org/html/2601.12752v1); [GitHub](https://github.com/naqchoalimehdi/SoundPlot-An-Open-Source-Framework-for-Birdsong-Acoustic-Analysis-and-Neural-Synthesis-)

**Google "Bird Sounds" AI Experiment (2017, Kyle McDonald, Manny Tan and others).** A **2D t-SNE map** of thousands of Macaulay Library bird recordings, built without labels. Clicking a point plays the sound. It is a static map of sounds, not a trajectory. [U: search snippets and the Google Experiments landing page title only; the page was not read in full], [Experiments with Google](https://experiments.withgoogle.com/bird-sounds)

**Neural (not acoustic) 3D trajectories, a possible source of confusion.**
- HVC and RA population activity during zebra finch singing lies on low-dimensional manifolds, with "temporally structured trajectories". These latent trajectories predict syllable transitions. [V: abstract and one passage, PMC11261980], [PMC11261980](https://pmc.ncbi.nlm.nih.gov/articles/PMC11261980)
- A 2024 arXiv paper (2407.06244) shows HVC trajectories on a 3-factor GPFA manifold, coloured by syllable. [U: search snippet only], [arXiv 2407.06244](https://arxiv.org/html/2407.06244v1)

### Inferences
- The best match for "a bird song as a moving point through an embedding" is Goffinet et al. 2021, Figure 6-video 2: a moving star through a 2D UMAP while the song plays. Sainburg et al.'s Figure 1 3D illustration is the best match for a "3D" picture. Neural-manifold videos from HVC/RA papers are a third possibility. None of the sources found shows a learned 3D or 5D acoustic embedding animated as a moving string, so the memory may combine two of these.
- No primary source found uses PHATE or contrastive embeddings for frame-by-frame song trajectories.

### Gaps
- Earth Species Project demos: I found the AVES encoder paper (self-supervised, open source, [arXiv 2210.14493](https://arxiv.org/abs/2210.14493)) [V: abstract], but no ESP trajectory demo. Not searched in depth.
- BirdNET and Perch: only their use as fixed clip embeddings for transfer learning was found, not as frame-by-frame trajectories (see Q3).
- The Sainburg et al. Table 1 values (HDBSCAN versus hand labels) were not in the text that was read.

## 2. What did trajectories reveal that spectrograms, hand labels or human listening did not?

### Takeaway
Latent spaces exposed sub-types inside syllables that humans had labelled as one type (Bengalese finch). They exposed the narrower variability of female-directed song more clearly than standard acoustic features (zebra finch), separated mouse strains and individuals, and showed that mouse USVs form a continuum rather than discrete types. Over development, nearest-neighbour trajectories split song change into a slow learning direction and fast within-day changes that are mostly lost overnight.

### Cited findings
- **Sounds labelled the same separate in latent space.** In Bengalese finch song, many hand-labelled syllable categories split into several HDBSCAN clusters with different transition patterns, which suggests different syntactic roles. Hidden Markov models on the HDBSCAN-derived states captured sequence dynamics better than hand labels in 13 of 15 birds (ΔAIC > 2.0). [V: PLOS full text], [Sainburg et al. 2020](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008228)
- **Human speech in the same framework.** On Buckeye corpus words projected with 4 ms windows, "day" and "say" show a sharp transition into the shared "ey" sound, while "way" moves into it smoothly. The "t" trajectories of "take" and "talk" diverge only as they approach the next vowel, and "eh" in "them" and "then" behaves similarly. Phonemes that share phonetic features occupy separate regions but change smoothly rather than forming discrete clusters. [V: PLOS full text, Fig 18], same source
- **Songbirds cluster, mammals form continua.** Songbird vocalisations were significantly more clustered than mammalian ones (χ²(1) = 20, p < 10⁻⁵, Hopkins statistic). Mouse USVs formed a single cluster, and marmoset phee calls formed one overlapping continuum. [V: PLOS full text], same source
- **Goffinet's continuum finding for mice.** "Even the most acoustically disparate [mouse] syllables can be connected with a sequence of syllables exhibiting more-or-less smooth acoustic variation", which is not true of zebra finch syllables. Gaussian mixture model clusters were nearly perfectly consistent for zebra finch (six clusters) but much less consistent for mouse beyond two clusters. [V: PMC full text], [Goffinet et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/)
- **Mouse sequences.** USV order within a sequence is not random. Some latent trajectories occur more often in certain parts of a sequence, and shorter, quieter USVs tend to come near the end. [V: PLOS full text, Fig 17], [Sainburg et al. 2020](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008228)
- **Social context (directed versus undirected song).** One male zebra finch was recorded over 2 days (14,270 syllables, 1,100 of them directed). Measured with a variability index, the narrowing of variability in directed song was 27–37% in VAE features but only 0–20% in Sound Analysis Pro features. The shotgun VAE recovered the narrowing on a timescale of tens of milliseconds, for every syllable, not only harmonic ones. Latent features also beat SAP features at predicting social context, mouse strain and mouse identity (Appendix 1 tables). [V: PMC full text], [Goffinet et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/)
- **Individual and group identity.** Latent-space repertoires of 36 mice (118 sessions, 156,180 syllables) grouped mainly by genetic background, then by individual. Each mouse's repertoire stayed close to itself across days. C57BL/6 mice produced mostly noisy USVs, while DBA/2 mice produced a wider range, including short low-frequency syllables. [V: PMC full text], same source
- **Caller identity in UMAP (Sainburg et al.).** Silhouette scores by caller: macaque coo 0.378, zebra finch distance call 0.615, fruit bat −0.078, marmoset phee −0.062. So caller identity separates for some species but not others. [V: PLOS full text], [Sainburg et al. 2020](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008228)
- **Tutor-to-pupil copying.** With 10 tutor/pupil pairs, the shotgun VAE plus a maximum mean discrepancy (MMD) matrix indexed by continuous time-in-motif shows which stretches of song were copied well. The syllable-level analysis flagged a fused pupil syllable "AB" as different from the tutor's "A" and "B", while the continuous shotgun analysis showed high similarity through those syllables. [V: PMC full text], [Goffinet et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/)
- **Learning over development.** In 5 male zebra finches recorded from 35 to 123 days post hatch, a "repertoire dating" trajectory found a slow direction of change (DiSC). Within-day gains of typical renditions along the DiSC were mostly kept overnight, but the large within-day gains of the most regressive renditions were mostly lost. Much within-day change was not aligned with the DiSC. Single acoustic features showed weak consolidation (median consolidation index −0.67 for 32 acoustic features, −0.64 for random spectral projections), which the authors attribute to that misalignment. The most regressive renditions came at the start and end of bouts. Entropy variance alone failed to recover these patterns. [V: PMC7610670 full text via the page-reading tool], [Kollmorgen et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7610670)
- **Circadian variability.** Generative VAE-space models reproduce circadian changes in song variability. Overnight "regression" at immature quantiles emerges from a fluctuating daily pattern of rendition-to-rendition variability. Simulations with that pattern removed show no overnight regression. [V: abstract], [Brudner et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10150982)
- **"Trajectory variance" (arXiv 2607.03496, 2026).** A displacement model predicts age-conditioned shifts in autoencoder latent space, and the variance of those predictions gives a per-vocalisation plasticity score. In 3 zebra finches (183K–274K vocalisations), it separated learned syllables from innate calls (Cohen's d = 0.29–0.57, AUC = 0.58–0.67 after controlling for duration) and correlated with spectral flatness (r = −0.48 to −0.75). [V: abstract only], [arXiv 2607.03496](https://arxiv.org/abs/2607.03496)
- **Learned versus human-designed similarity.** Zebra finches' own similarity judgements (collected by operant conditioning) were matched better than chance by Raven, Sound Analysis Pro and Luscinia, but not closely. A deep embedding trained on the birds' decisions came closer. [V: abstract], [Zandberg et al. 2024, PLOS CB](https://pmc.ncbi.nlm.nih.gov/articles/PMC11333001)
- **Parrots.** VAE methods show contact calls converging within affiliated groups while each individual keeps unique features. [V: abstract fragment only], [Zhao et al. 2023, Current Biology](https://pmc.ncbi.nlm.nih.gov/articles/PMC10799565)
- **Gerbils.** A VAE over 583,237 vocalisations found a larger repertoire than previously reported and family-specific repertoire use. [V: abstract only], [Peterson et al., eLife](https://pmc.ncbi.nlm.nih.gov/articles/PMC11398318)

### Inferences
- The most transferable result for a voice tool is the directed-versus-undirected finding. A change in the speaker's state showed up as a **change in spread (variability) around the same trajectory**, not as a new region of the space. Learned features detected it better than hand-picked ones.
- Several studies show that a "same-sounding" unit can hold sub-types that differ in context (Bengalese finch sub-clusters; the speech "ey" approached differently from "d", "s" and "w"). This supports comparing a speaker's trajectory only against the same speaker's own trajectory for **matched content**, not against a global template.

### Gaps
- No primary source found ties animal latent trajectories to stress or arousal specifically. Only social context (directed song), development, circadian state, identity and strain were found.
- No bat, whale or canary study using frame-by-frame trajectories was found within this budget. Sainburg et al. covers bat, canary and beaked whale only at the clustering level.

## 3. How was trajectory similarity or deviation measured?

### Takeaway
None of the core papers used DTW on latent trajectories. They compared distributions or neighbourhoods instead: MMD between latent point sets, a robust variance index around a median centre, nearest-neighbour "repertoire time" and mixing matrices, and silhouette, V-measure and Hopkins statistics for cluster structure. Timing differences were handled by **time-warping renditions before embedding**, not by DTW in latent space.

### Cited findings
- **Variability index (Goffinet).** V.I. = min over points z of ρ(z), where ρ(z) = median over z_j of ‖z − z_j‖². This is a robust variance around the most central point. For the continuous-time version, the centre is approximated by the coordinate-wise median at each time point. Results are reported as directed relative to undirected. [V: PMC methods], [Goffinet et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/)
- **Maximum mean discrepancy (Goffinet).** MMD uses a Gaussian kernel whose width is the median pairwise distance (Fig 4), or 25% of it to focus on finer differences (tutor/pupil, Fig 7). It is computed between sets of latent means per recording, and repertoire distances are shown with t-SNE or agglomerative clustering. [V: PMC methods], same source
- **Time alignment (Goffinet).** Renditions were jointly aligned with piecewise-linear time warping (Williams et al. 2019) before training. 200 latent means were then sampled per rendition, evenly spaced in warped time. The non-warped version reproduces the result, but directed song lags at the start and leads at the end because of its faster tempo. [V: PMC methods and figure supplement], same source
- **Clustering-quality metrics.**
  - Goffinet: silhouette, Calinski–Harabasz and Davies–Bouldin indices, with 10-fold cross-validation against a Gaussian-noise null matched for covariance. [V: PMC methods], same source
  - Sainburg: silhouette scores (for example, Cassin's vireo: 0.054 on predefined features, 0.092 on UMAP of features, 0.252 on spectrograms, 0.772 on UMAP of spectrograms); homogeneity, completeness and V-measure (swamp sparrow V-measure 0.672 and 0.719 at two sites); Hopkins statistic; HMM comparison by AIC. [V: PLOS full text], [Sainburg et al. 2020](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008228)
- **Nearest-neighbour statistics (Kollmorgen).**
  - Repertoire time is the median production time of a rendition's K neighbours. Renditions with a repertoire time earlier than their production time are "regressions"; later ones are "anticipations".
  - Mixing matrices compare neighbour-time histograms with a shuffled null, expressed as log2 mixing ratios.
  - A consolidation index runs from about −1 (none kept overnight) to about 0 (all kept); values above 0 suggest offline learning.
  - Statistics are computed in the original space, not in t-SNE.
  [V: PMC full text], [Kollmorgen et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7610670)
- **Normalised mutual information** against expert labels is used to benchmark auto-encoder embeddings on 7 datasets from 6 species. [V: abstract and passage], [Best et al. 2023, PLOS ONE](https://pmc.ncbi.nlm.nih.gov/articles/PMC10332598)

### Inferences
- For a speech tool, the closest tested recipe is: align each speaker's renditions (time-warp or force-align to the same words), embed frames, then compare a new segment against the speaker's own baseline with (a) MMD between point sets and (b) a robust variability index per time point. Both are nonparametric and have been shown to catch subtle state changes (directed song).
- DTW distance to a per-speaker template is a reasonable engineering choice, but none of the sources read validated it in latent space. It should be treated as untested here.

### Gaps
- No source compared DTW, MMD and neighbour statistics on the same data, so which one is most sensitive is unknown.
- No standard way of computing entropy over a latent trajectory was found in these papers. Kollmorgen used entropy variance only as a baseline that failed.

## 4. Which of these carry over to human speech, and what are the pitfalls?

### Takeaway
The methods do carry over in a technical sense. Sainburg et al. ran the same windowed-UMAP trajectories on conversational English, and speech-trained self-supervised models separate individual marmoset callers. The pitfalls are serious, though. 2D UMAP and t-SNE distort distances and depend on parameters, so measurements must be made in the full latent space. Recording context (microphone, room, session) can masquerade as identity or state. A 2026 study of 13 datasets found that random clip splits and recording background substantially inflate individual re-identification accuracy.

### Cited findings
- **Carry-over to speech.** Windowed UMAP trajectories on Buckeye corpus speech showed context effects in how words move into a shared vowel (see Q2). [V: PLOS full text], [Sainburg et al. 2020](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008228)
- **Speech models applied to animals.** Eleven self-supervised models pre-trained on human speech produce embeddings that distinguish individual marmoset callers without fine-tuning. [V: abstract], [Sarkar and Magimai-Doss, arXiv 2305.14035](https://arxiv.org/abs/2305.14035)
- **Bird-trained embeddings transfer widely.**
  - BirdNET and Perch embeddings support few-shot classification of bats, marine mammals, amphibians and bird dialects, and beat general audio models on those tasks. [V: abstract], [Ghani et al. 2023, Sci Rep](https://pmc.ncbi.nlm.nih.gov/articles/PMC10739890)
  - BirdNET embeddings distinguish 11 individual North Atlantic right whales (234 samples). [V: abstract], [Tolkova et al. 2025, PLOS CB](https://pmc.ncbi.nlm.nih.gov/articles/PMC13345461)
  - Perch 2.0 gives the best linear-probe result on BEANS in one comparative review. [V: abstract], [Schwinger et al., arXiv 2508.01277](https://arxiv.org/abs/2508.01277)
  - Perch 2.0 also transfers to marine mammal tasks. [V: abstract], [Burns et al., arXiv 2512.03219](https://arxiv.org/abs/2512.03219)
- **UMAP caveats stated by the AVGN authors.**
  - Structure can be heavily biased by parameter choices.
  - UMAP keeps local more than global structure and does not keep density, so distances between clusters are less meaningful than in PCA or MDS.
  - Euclidean spectrogram distance may not match perception.
  - Background noise affects projections.
  - UMAP is weak on small datasets.
  - Cross-species comparisons are not well controlled because recording conditions differ.
  [V: PLOS full text, Discussion], [Sainburg et al. 2020](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008228)
- **t-SNE neighbours are not true neighbours,** so Kollmorgen et al. computed all statistics in the original high-dimensional space. [V: PMC full text], [Kollmorgen et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7610670)
- **VAE caveats (Goffinet).**
  - The VAE must be trained per dataset (about 1 hour on a GPU), and cross-dataset comparison needs joint training.
  - Its features are less interpretable than named acoustic features.
  - Retraining gives less consistent layouts for well-separated clusters (zebra finch).
  - Noise syllables formed their own cluster and had to be removed: 15,712 of 17,400 syllables were kept.
  [V: PMC full text], [Goffinet et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8213406/)
- **General distortion evidence from single-cell genomics.**
  - For near-equidistant points, the variance of pairwise distances in UMAP space rose roughly 135 to 1,040 times. [U: search summary of the bioRxiv preprint; the PDF was not opened], [Chari and Pachter preprint](https://www.biorxiv.org/content/10.1101/2021.08.25.457696v2.full.pdf)
  - 2D embeddings had mean Jaccard distance above 0.7 from the true high-dimensional neighbours. [U: search summary], [Chari and Pachter 2023, PLOS CB](https://pmc.ncbi.nlm.nih.gov/articles/PMC10434946)
  - A rebuttal argues that UMAP and t-SNE keep neighbourhoods well enough for visualisation, while agreeing that 2D plots distort distances and should not be used for quantitative analysis. [U: search summary], [Lause, Berens and Kobak 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11446450)
- **Recording context inflates identity accuracy (Wallington and Lighten, bioRxiv 2026, Xeroth AI).**
  - Four diagnostics (split by session, background-only recordings, and others) were applied to 13 public datasets from 9 species and 7 studies.
  - Both random clip splitting and recording context "can substantially inflate re-ID accuracy in birds, whichever neural network is used".
  - In one mixture, a classifier reached 0.641 accuracy when the call was 10 dB above the background, against 0.100 chance.
  - An earlier bonobo study cited in the paper found that a random clip split gave 12.5 percentage points more accuracy than a split keeping related calls apart.
  [U: excerpts in search snippets of the PDF and supplement only; the full text was not read, and the bioRxiv page returned HTTP 429], [bioRxiv PDF](https://biorxiv.org/content/biorxiv/early/2026/10/09/2026.10.08.757537.full.pdf); [project page](https://open.xeroth.ai/research/acoustic-re-id-research)
- **Practical guide.** Thomas et al. 2022 (J. Animal Ecology, with Sainburg as co-author) is a practical guide to unsupervised spectrogram latent spaces. [U: title and abstract fragment only; full text not licensed in the index], [PubMed 35657634](https://pubmed.ncbi.nlm.nih.gov/35657634/)

### Inferences
- For a voice-deception trajectory feature:
  - Compute all distances (MMD, variability index, DTW) in the full latent space (for example, 5–32 dimensions). Use the 2D or 3D UMAP only to draw the "moving point" for users.
  - Split evaluation data by **session and speaker, never by clip**.
  - Include background-only and channel-swap controls, because a change in microphone or room can look like a change in state.
- Animal results show that trajectories detect state shifts **within one individual against its own baseline** (directed song, circadian variability). None of them shows that a trajectory reveals a hidden intention. The carry-over to lying is a hypothesis, not something these studies support.

### Gaps
- No study found tests latent-trajectory deviation for deception, stress or cognitive load in human speech. That would be new work.
- The full Wallington and Lighten numbers per species and per split were not read.
