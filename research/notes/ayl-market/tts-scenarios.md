# Local TTS for scripted truth-then-lie scenarios, and what such synthetic data can and cannot teach a voice model

Research date: 2026-12-30. Model cards, licence files, repositories and papers were read. Nothing was installed, downloaded, generated or listened to.
This note builds on `research/notes/ayl-model/synthetic-cues-transfer.md`. That note already covers YOLO-Stutter, LLM-Dys, LibriStutter, Korzekwa, "Synthetic Speech, Real Signal", DisSpeech, AADD, Goupil 2021, Kirkland 2022, Levitan 2018, splice artefacts (Negroni 2024) and deepfake shortcut audits. None of that is repeated here.

Marks used on every claim:
- **VERIFIED (what was read, 2026-12-30)**: checked at the primary source.
- **UNVERIFIED (why)**: abstract only, secondary citation, or my own inference.

Hard rule for everything below: no voice cloning of any identifiable real person. Only built-in voices, voices designed from a text description, or a voice from a consenting participant. Several of the "best" models only work by cloning a reference clip; that is flagged.

---

## Q1. Which local TTS models allow style or prosody control, with a licence that permits research and redistributable test data for an MIT-licensed project?

### Takeaway
For data that can ship inside an MIT project, the safe set is models whose **weights** are Apache 2.0 or MIT. Among those, Qwen3-TTS (VoiceDesign and CustomVoice), VoxCPM2, ZONOS3-Mini and Parler-TTS give voices without cloning plus some prosody control. Dia, Orpheus and Chatterbox add non-speech sounds such as laughs and sighs. The models with the finest pause control (Higgs TTS 3) or the broadest voice design (OmniVoice, F5-TTS) are non-commercial, so their output should stay out of a shipped MIT test set. One important local finding: the cached Qwen3-TTS entry holds no weights at all.

### Cited Findings

**Local cache check (read-only, `ls ~/.cache/huggingface/hub`)**
- The only TTS entry is `models--Qwen--Qwen3-TTS-12Hz-1.7B-Base`. It is 12 KB and contains only `refs/main`, with no `snapshots` folder. So the weights were never downloaded, or were removed. VERIFIED (directory listing and `du`, 2026-12-30).
- Also, the **Base** variant is the voice-clone model: it needs `ref_audio` (a reference clip) to make speech. It cannot make a voice from a description. Voice design without cloning needs the separate **VoiceDesign** checkpoint. Fixed built-in voices need **CustomVoice**. VERIFIED (Qwen3-TTS GitHub README read, 2026-12-30), [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)

**Comparison table.** Sources and marks are in the bullets that follow. "Weights licence" is the licence of the downloadable model, which is what governs generated audio.

| Model | Weights licence | Voices without cloning | Prosody or paralinguistic control (as documented) | Size / speed notes |
|---|---|---|---|---|
| Qwen3-TTS 1.7B VoiceDesign | Apache 2.0 | Voice designed from a free-text description | Natural-language `instruct` for "timbre, emotion, and prosody" | 1.9B parameters; streaming, 97 ms first audio (vendor claim) |
| Qwen3-TTS 1.7B / 0.6B CustomVoice | Apache 2.0 | 9 built-in voices (2 native English: Ryan, Aiden) | 1.7B: `instruct` style control; 0.6B: none | as above |
| Qwen3-TTS Base | Apache 2.0 | None (clone only) | none | cached entry is empty |
| VoxCPM2 (OpenBMB) | Apache 2.0 | Voice design from a description in parentheses | Style hints such as "(slightly faster, cheerful tone)" | 2B; about 8 GB VRAM; RTF about 0.30 on an RTX 4090 (vendor) |
| ZONOS3-Mini (Zyphra, Dec 2026) | Apache 2.0 | 27 shipped voice files | `speaking_rate` (30 buckets), `loudness` in LUFS (10 buckets); vendor says word-level emotion and pace | 100M active parameters |
| Parler-TTS Large v1 | Apache 2.0 | 34 named speakers, or a random voice from a description | Text description of speaking rate, pitch, noise, reverberation | 2.3B |
| Kokoro-82M | Apache 2.0 | 54 voices in 8 languages | No style prompt documented on the card | 82M; very fast |
| Dia-1.6B | Apache 2.0 | No fixed voice; a seed or audio prompt keeps it stable | `(laughs)`, `(sighs)`, `(clears throat)`, `(inhales)`, `(mumbles)` and others; two speakers `[S1] [S2]` | about 10 GB VRAM; English only |
| Orpheus 3B (Canopy) | Apache 2.0 (HF tag), gated | 8 English voices (tara, leah, jess, leo, dan, mia, zac, zoe) | `<laugh> <chuckle> <sigh> <cough> <sniffle> <groan> <yawn> <gasp>`; fillers written into text | 3.8B; vLLM |
| Chatterbox / Chatterbox-Turbo (Resemble) | MIT | Original model makes a default voice; Turbo example needs a reference clip | Original: "exaggeration" and CFG; Turbo: `[cough] [laugh] [chuckle]` | Turbo 350M |
| Fun-CosyVoice3-0.5B | Apache 2.0 | Zero-shot from a prompt clip (cloning-style) | Instructions for emotion, speed, volume, dialect | 0.5B |
| Caramel-2 (Dec 2026) | Apache 2.0 | 2 English voices | Pause tags `<p:200> <p:500> <p:900>`; typed "um" and "I... I"; 6 tones incl. "thinking" | 1.1B; built for Apple MLX, CUDA port untested by vendor |
| MeloTTS, Piper | MIT (code/weights); Piper voices each carry their **dataset** licence | Many fixed voices | Speed only, as far as read | very small; CPU |
| Higgs TTS 3 4B (Boson) | **Research and non-commercial** | Clone-based | 21 emotions; `speed_*`, `pitch_low/high`, `expressive_*`; inline `pause`, `long_pause`; sfx incl. `sigh` | 4B |
| OmniVoice (k2-fsa) | Code Apache; **weights CC-BY-NC** | Voice design by attributes (gender, age, pitch, accent, whisper) | Non-verbal symbols such as `[laughter]` | RTF 0.025 (vendor) |
| F5-TTS | **Weights CC-BY-NC 4.0** | Clone only | Speed | 0.3B |
| XTTS-v2 (Coqui) | **CPML: non-commercial, covers outputs too** | Clone-based | none documented |, |
| StyleTTS 2 | Code MIT; pre-trained models carry a **disclosure duty** | Clone/reference-style | Style diffusion |, |
| Fish Audio Drama 3 (Dec 2026) | Fish Audio Community Licence (free under USD 500k revenue) | Clone-based; up to 16 speakers | Inline `[sighs]`, `[laughs]`; edit by continuation | 35B MoE, FP8; likely does not fit 20 GB (inference) |

**Per-model evidence**
- **Qwen3-TTS.**
  - Licence Apache 2.0 on Base, VoiceDesign and CustomVoice. VERIFIED (HF metadata via Hub tool), [Base](https://hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base), [VoiceDesign](https://hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign), [CustomVoice](https://hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)
  - Model table and 9 speakers (Vivian, Serena, Uncle_Fu, Dylan, Eric, Ryan, Aiden, Ono_Anna, Sohee); only the 1.7B models have instruction control. Documented workflow: design a voice with VoiceDesign, then reuse that designed clip as a clone prompt for consistency across many lines. Example instruction: "Male, 17 years old, tenor range, gaining confidence...". Fine-tuning scripts are provided. VERIFIED (GitHub README read), [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
  - The README lists no explicit pause, filler or timing tags. Control is through free text only. VERIFIED (same README, searched for pause/rate terms).
  - English WER 1.24 on Seed-TTS test-en for the 1.7B Base. VERIFIED (HF card), but the 97 ms latency is a vendor claim not tested here.
- **VoxCPM2.** Apache 2.0, "free for commercial use"; voice design from description; style guidance during cloning; about 8 GB VRAM; RTF about 0.30 on an RTX 4090; 48 kHz output. VERIFIED (HF card read), [openbmb/VoxCPM2](https://hf.co/openbmb/VoxCPM2)
- **ZONOS3-Mini.** Apache 2.0; 27 voices shipped as `voices/<Name>.safetensors`, "each holding the codes of a reference clip"; `speaking_rate` in UTF-8 bytes per second, 6.5 to 29.3 in 30 buckets, and loudness −29.8 to −16.0 LUFS. The card claims emotion and pace steering "down to individual words", but that part was not in the section read. VERIFIED (HF card read in part), [Zyphra/ZONOS3-Mini](https://hf.co/Zyphra/ZONOS3-Mini). The origin of the 27 reference clips is not stated in what was read. UNVERIFIED (provenance not found).
- **Parler-TTS Large v1.** Apache 2.0; 2.2B; 45K hours; speaking rate, pitch, noise and reverberation set by a text description; 34 named speakers for consistency. VERIFIED (HF card read), [parler-tts-large-v1](https://hf.co/parler-tts/parler-tts-large-v1)
- **Kokoro-82M.** Apache 2.0; 54 voices, 8 languages; trained on public-domain, permissive and synthetic audio from closed TTS providers ("no ... custom voice clones"). VERIFIED (HF card read), [hexgrad/Kokoro-82M](https://hf.co/hexgrad/Kokoro-82M). No style or emotion prompt is documented on the card. VERIFIED (card read, first 5 KB).
- **Dia-1.6B.** Apache 2.0; tag list as in the table, with the warning that tags "might result in unexpected output"; voices change every run unless seeded or prompted; about 10 GB VRAM; about 40 tokens/s on an A4000, where 86 tokens are 1 s of audio (slower than real time on that card). Its own terms forbid audio "resembling real individuals without permission" and "misleading content". VERIFIED (HF card read), [nari-labs/Dia-1.6B](https://hf.co/nari-labs/Dia-1.6B)
- **Orpheus.** Voices and tags as in the table; the example prompt writes "um" directly into the text; higher temperature and repetition penalty make it speak faster. The developer also warns that training on synthetic speech "produces worse results ... synthetic voices lack diversity and map to the same set of tokens". VERIFIED (GitHub README read), [canopyai/Orpheus-TTS](https://github.com/canopyai/Orpheus-TTS). The HF card is gated and could not be read; licence Apache 2.0 is from HF metadata only. VERIFIED (metadata), card text UNVERIFIED (gated).
- **Chatterbox.** MIT. Turbo has native `[cough]`, `[laugh]`, `[chuckle]` "and more", and its example comment says generation "requires a reference clip for voice cloning". VERIFIED (HF card read), [ResembleAI/chatterbox-turbo](https://hf.co/ResembleAI/chatterbox-turbo)
- **Fun-CosyVoice3.** Apache 2.0; instructions for "languages, dialects, emotions, speed, volume"; zero-shot prompting from a clip. VERIFIED (HF card read), [Fun-CosyVoice3-0.5B-2512](https://hf.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)
- **Caramel-2.** Apache 2.0, "free to use, including commercially"; two English voices; pause tags are "hints, so the exact length varies"; hesitations and stutters are typed; laughs and breaths come on their own with no tag; tested only on Macs. VERIFIED (HF card read), [naklecha/caramel-2](https://hf.co/naklecha/caramel-2)
- **Piper.** Repo tagged MIT, but each voice names its own dataset licence. Example: `en_US-lessac` points to the Blizzard 2013 Lessac licence. VERIFIED (HF metadata and MODEL_CARD read), [rhasspy/piper-voices](https://hf.co/rhasspy/piper-voices). The Lessac licence terms were not read. UNVERIFIED.
- **MeloTTS-English.** MIT on HF metadata (the card's language tag says "ko", which looks like a metadata error). VERIFIED (metadata only), [myshell-ai/MeloTTS-English](https://hf.co/myshell-ai/MeloTTS-English)
- **Higgs TTS 3.** "Research and Non-Commercial License"; production or embedding in a product needs a separate licence; full tag catalogue (43 tags) with inline `<|prosody:pause|>` and `<|prosody:long_pause|>`; "speed_very_slow only slows the model to roughly ~5s" and longer pauses are advised for slower delivery. VERIFIED (HF card and PROMPTING.md read), [bosonai/higgs-tts-3-4b](https://hf.co/bosonai/higgs-tts-3-4b). Higgs Audio 2 uses a Llama-3-derived community licence. VERIFIED (LICENSE first 2.5 KB read), [higgs-tts-2-3b-base](https://hf.co/bosonai/higgs-tts-2-3b-base)
- **OmniVoice.** Code Apache 2.0, "pre-trained model is licensed under the CC-BY-NC due to constraints from its training data (e.g., Emilia)". VERIFIED (HF card read), [k2-fsa/OmniVoice](https://hf.co/k2-fsa/OmniVoice)
- **F5-TTS.** Weights CC-BY-NC 4.0, trained on Emilia. VERIFIED (HF metadata), [SWivid/F5-TTS](https://hf.co/SWivid/F5-TTS)
- **XTTS-v2.** CPML "allows only non-commercial use of a machine learning model and its outputs"; "Use of the model to train other models for commercial use is not a non-commercial purpose"; anyone who gets the output must also get the licence terms. VERIFIED (LICENSE.txt read), [coqui/XTTS-v2](https://hf.co/coqui/XTTS-v2)
- **StyleTTS 2.** Code MIT. Pre-trained models: users must "inform the listeners that the speech samples are synthesized" unless they have the speaker's permission. The inference phonemizer is GPL, so an MIT-only package uses gruut at lower quality. VERIFIED (GitHub README read), [yl4579/StyleTTS2](https://github.com/yl4579/StyleTTS2)
- **Fish Audio Drama 3.** 35B parameters, 3B active, FP8 experts; licence free for research and for commercial use only under USD 500,000 annual revenue. VERIFIED (HF card and LICENSE first 3.5 KB read), [fishaudio/drama-3](https://hf.co/fishaudio/drama-3)
- **IndexTTS-2.** Emotion and duration control are claimed in the title. No licence is shown on the HF card. UNVERIFIED (licence not found on the card; the GitHub licence was not read), [IndexTeam/IndexTTS-2](https://hf.co/IndexTeam/IndexTTS-2)
- **Other 2026 releases** seen in the Hub's 30-day likes list but not read: neutts-mini-1, Chotu-TTS, Libra-TTS, LLaDA3.0-Live, pokka, voxtream3, fishaudio s2-pro, gradium phonon. UNVERIFIED (names from the Hub listing only, 2026-12-30).

### Inferences
- **Recommended primary set for the shipped test data:** Qwen3-TTS VoiceDesign plus CustomVoice (designed English voices, free-text style), VoxCPM2 (a second, independent architecture with voice design), and ZONOS3-Mini or Parler-TTS (numeric or described speaking rate). Two or three unrelated synthesisers are needed anyway so that a model cannot learn one vocoder's fingerprint (see Q4).
- **Use non-commercial models only for internal checks** (for example, Higgs TTS 3 for its pause tags), and never mix their audio into anything the MIT project redistributes. The CPML and CC-BY-NC terms explicitly or plausibly reach outputs.
- **Built-in voices are not automatically clean.** ZONOS3's voices are codes of reference clips of unstated origin, and Orpheus voices are presumably recorded speakers. Designed voices (Qwen3-TTS VoiceDesign, VoxCPM2, Parler descriptions) are the cleanest route for "no real person". Inference, not checked.
- **20 GB VRAM:** every Apache/MIT model above is 4B parameters or less, so each should fit in bf16 one at a time. Drama 3 at 35B FP8 should not fit. Inference from parameter counts; no model was run.
- For the user's earlier "Qwen3-TTS is already local" assumption: it is not. The VoiceDesign checkpoint would need a fresh download of about 4 GB (estimated from 1.9B parameters in bf16).

### Gaps
- No independent quality comparison was read; the open TTS arena and leaderboard Spaces exist but were not opened.
- VRAM and speed numbers are vendor claims; none were measured on this machine.
- Higgs TTS 3 output terms (beyond the "Creator Use Grant") and IndexTTS-2 licence were not read in full.

---

## Q2. Can any of them produce natural filled pauses, hesitations and latency changes on demand?

### Takeaway
Partly. Inline silent pauses are controllable in Higgs TTS 3 (non-commercial) and as rough hints in Caramel-2. Filled pauses are mostly made by typing "um" into the text (Orpheus, Caramel-2), and their sound and length are not controlled. Speaking rate is controllable in several models. **No open model documents exact control of response latency** (the silence before an answer starts). That has to be added outside the model, which brings back the splice risks covered in the earlier note. No model documents control of filled-pause duration. Nothing here was listened to, so "natural" is unverified for every model.

### Cited Findings
- **Silent pauses.**
  - Higgs TTS 3 has inline `pause` and `long_pause` tags. VERIFIED (PROMPTING.md read), [Higgs TTS 3](https://hf.co/bosonai/higgs-tts-3-4b/blob/main/PROMPTING.md)
  - Caramel-2 has `<p:200>`, `<p:500>`, `<p:900>`, but "they are hints, so the exact length varies". VERIFIED (HF card), [Caramel-2](https://hf.co/naklecha/caramel-2)
  - MAGIC-TTS (research paper, April 2026) claims to be "the first TTS model with explicit local timing control over token-level content duration and pause". UNVERIFIED (abstract only; weights and licence not checked), [arXiv 2604.21164](https://arxiv.org/abs/2604.21164)
- **Filled pauses and hesitations.**
  - Orpheus's own example prompt contains "um" in the text. VERIFIED (GitHub README), [Orpheus](https://github.com/canopyai/Orpheus-TTS)
  - Caramel-2: "Hesitations and stutters. Type them the way people say them, like 'um,' or 'I... I think so'". VERIFIED (HF card)
  - Dia and Chatterbox-Turbo tags cover laughs, sighs, coughs and breaths, not "um" or "uh". VERIFIED (HF cards)
  - Qwen3-TTS, VoxCPM2 and CosyVoice3 offer free-text style ("hesitant", "nervous" could be requested), with no documented filler tag. VERIFIED (READMEs read); whether a "hesitant" instruction actually adds fillers is UNVERIFIED (not tested).
  - An LLM-plus-TTS pipeline that inserts disfluencies raised perceived spontaneity in a user study, with a slight loss of intelligibility. UNVERIFIED (abstract only; TTS used not read), [Hassan et al., arXiv 2412.12710](https://arxiv.org/abs/2412.12710)
- **Speaking rate.** ZONOS3-Mini `speaking_rate` buckets; Parler description; Higgs `speed_*`; Qwen3/VoxCPM2/CosyVoice3 free text. VERIFIED (cards read, see Q1).
- **Latency (time before the answer).** No card read documents a "start delay" control. VERIFIED by absence in the cards read; this is not proof that no model has it.
- **Fixed silences as an artefact in a published TTS benchmark.** SpeechMentalManip rendered each turn with ElevenLabs, then joined turns "with normalized loudness and controlled inter-turn silences (0.2s)". VERIFIED (full text read in part), [Chen et al. 2026, arXiv 2601.08342](https://arxiv.org/abs/2601.08342). A constant 0.2 s gap means turn timing carries no information there, which is the opposite of what a latency cue needs.
- **Real-speech sizes to aim for** (so planted cues are not cartoonish):
  - Italian within-subject study (n = 19): response latency median 1,200.77 ms when lying vs 775.26 ms when truthful (r = −0.51); speech rate 1.95 vs 2.10 words/s (d = 0.447); mean pitch 160.88 vs 160.67 Hz (d = 0.006, no effect). VERIFIED (PMC full text read), [Spence, Villar and Arciuli 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3498872/)
  - Online social-deduction game (14 players, 116 lies, 350 truths): lies were 2.08 times as likely to contain silent pauses, and those pauses were 1.76 times longer; 2.88 times as likely to contain filled pauses (only 5.9% of truthful statements had one); no measurable pitch effect. VERIFIED (PMC full text read), [Zhang, McGettigan and Belyk 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8836341/)
  - Sporer and Schwandt's 2006 meta-analysis (41 studies): only pitch (d = 0.268) and response latency (d = 0.177) were reliably linked to deception. VERIFIED as cited in Spence et al. 2012 (secondary; the meta-analysis itself was not read).
  - Luke 2019 argues that several reported cue effects are "highly exaggerated". UNVERIFIED (abstract only), [Luke 2019](https://doi.org/10.1177/1745691619838258)
  - Loy, Rohde and Corley 2018 found speakers were *less* likely to produce the cues listeners link with lying when they lied. VERIFIED (abstract read via the paper index; this upgrades the earlier note's unverified entry only for the abstract), [PMC6634475](https://pmc.ncbi.nlm.nih.gov/articles/PMC6634475/)

### Inferences
- **Latency must be planted after synthesis.** Render the answer, then add pre-answer silence made from the same render's own noise floor (not digital zeros), using the overlap-add rules in the earlier note. Every truthful clip must go through the same step with its own measured gap, or the step itself becomes the label.
- **Use distributions, not fixed numbers.** Zhang et al. modelled pauses as a zero-inflated gamma. A planted cue should change the *probability* and *length* of pauses (for example, ×2 presence and ×1.76 duration) and leave many deceptive turns with no pause at all. A cue that appears in every lie is not realistic.
- **Pitch should mostly be left alone.** Two within-subject studies found no pitch effect; the meta-analytic d = 0.27 is small and may be inflated. Planting a pitch rise would teach the listener stereotype from Goupil 2021 (earlier note), not production.
- **Filled pauses via typed "um" are risky labels.** If "um" is in the deceptive script text, the ASR transcript also contains it, so a text model gets the label for free. Fillers must appear at matched rates in both conditions' texts, or be added in a way that a transcript-only baseline cannot use (see Q4).

### Gaps
- No open-model evaluation of filled-pause naturalness or tag accuracy was read (no listening test, no measurement of whether `<p:500>` gives about 500 ms).
- MAGIC-TTS weights, licence and real-speech results were not checked.

---

## Q3. What is the evidence that TTS-rendered training data helps on real paralinguistic or deception tasks?

### Takeaway
For emotion, synthetic speech helps a little when mixed carefully with real data (+4 accuracy points on IEMOCAP), and a model trained only on synthetic emotional speech reached 70.6% and 74.2% on two **acted** real datasets. Plain mixing did not help, and too much synthetic data hurt. For deception there is no TTS study at all. The two closest results are discouraging: a model trained on synthetic deception data fell sharply on real military-exercise data, and text-based deception models that look strong on standard sets drop to chance once dataset artefacts are removed. So TTS data can plausibly teach a model *where an acoustic change happens*; nothing shows it teaches *lying*.

### Cited Findings
- **Emotion: mixing synthetic with real (Ma et al. 2023).**
  - GPT-4 wrote emotion-matched text; Azure emotional TTS rendered it with 9 voices; about 8.8 h used; data2vec features; IEMOCAP leave-one-session-out.
  - Random mixing did not help (WA 64.24 vs baseline 64.52). Transfer learning (synthetic first, then real) gave 68.20; curriculum learning gave 68.57 WA / 70.86 UA.
  - Best ratio was synthetic:real = 1:2. "When the synthetic data continues to be added, the performance of the model begins to decline."
  - VERIFIED (arXiv full text read: sections 3.1–3.4, Tables 3–4), [arXiv 2309.10294](https://arxiv.org/abs/2309.10294)
- **Emotion: synthetic only, tested on real acted speech (EmoNet-Voice).**
  - Trained only on 5,000 h of GPT-4o-audio speech (11 voices, 4 languages, 40 emotions). Zero-shot on EmoDB 70.6% and RAVDESS 74.2%, against 98–99% for supervised models trained on those sets.
  - Anger 95.3% on EmoDB but boredom 28.4% and disgust 28.3%.
  - The authors' limitations: the speech was prompted acting "which differ[s] from spontaneous, real-world emotional speech", and a single generator "may also introduce model-specific acoustic artifacts or biases".
  - VERIFIED (arXiv full text read: section 4.2, Table 7, limitations), [arXiv 2506.09827](https://arxiv.org/abs/2506.09827)
  - Note that both test sets are themselves acted, so this is acted-to-acted transfer, not synthetic-to-spontaneous.
- **The gap also runs the other way.** Emotion models trained on real speech are "substantially misaligned" with human judgments when applied to synthesised speech. UNVERIFIED (abstract only), [Dr.EMO, arXiv 2612.01849](https://arxiv.org/abs/2612.01849)
- **Deception: synthetic training, real test (text features, not TTS).** On a military training exercise, classifiers trained on a balanced synthetic dataset (made with MOSTLY AI from LIWC features) reached F1 0.930 and AUC 0.978 on synthetic data, then "all supervised models showed substantial performance declines" on real data; the best real-data F1 was 0.519 (from a retrieval-augmented LLM). VERIFIED (abstract read), [Miller et al. 2026, Frontiers in AI, PMC13752212](https://pmc.ncbi.nlm.nih.gov/articles/PMC13752212/)
- **Deception from text is mostly dataset artefacts (DeFaBel).** When deception is defined as saying what you do not believe, separate from factual accuracy, "linguistic indicators commonly associated with deception do not generalize", and models that score well on other datasets "consistently perform near chance". LLMs used "factual correctness and the presence of subjective expressions" as proxies for truth. VERIFIED (arXiv full text read: introduction, results), [Velutharambath et al., arXiv 2505.13147](https://arxiv.org/abs/2505.13147)
- **Speaker leakage inflates deception scores.** On the Real-life Trial dataset, "the reported 75% accuracy is a speaker-leakage artifact"; under speaker-independent evaluation a compact on-device digest reached AUC 0.741. UNVERIFIED (abstract only), [arXiv 2606.22699](https://arxiv.org/abs/2606.22699)
- **TTS rendering of a deception-adjacent task.** SpeechMentalManip rendered manipulation dialogues with six ElevenLabs voices. An audio-language model had "higher precision but markedly lower recall on audio" than prior text results, and human agreement was lower for audio than text. The authors say the design "prioritizes experimental control and accessibility over ecological realism". VERIFIED (full text read in part), [arXiv 2601.08342](https://arxiv.org/abs/2601.08342). This is evaluation only; no model was trained on the TTS audio.
- **Machine-style confound in synthetic benchmarks.** A spoken misinformation benchmark built through TTS found "veracity-related and model-dependent machine-style signals, a key confound in synthetic hallucination benchmarks". UNVERIFIED (abstract only), [arXiv 2608.24707](https://arxiv.org/abs/2608.24707)
- **Earlier evidence** on dysfluency, pronunciation and cloned-voice paralinguistics (YOLO-Stutter, LLM-Dys, Korzekwa, "Synthetic Speech, Real Signal") is in the earlier note and not repeated.

### Inferences
- The defensible use of truth-then-lie TTS scripts is a **cue-change localisation benchmark and pre-training stage**, not lie-detector training. Report it as "detects a planted change in timing within one voice" and test separately on real deception data.
- If synthetic data is used for training at all, the Ma et al. recipe (pre-train on synthetic, then fine-tune on real; keep synthetic at or below about half the real amount) is the only measured way it helped. Mixing it in blindly did not help.
- DeFaBel is a direct warning for scripted lies: if an LLM writes the lie scripts, the lie text will differ in style from the truth text (hedging, vagueness, fewer details), and both a text model and an audio model reading words will learn that style. That is the "word content leaking the label" risk, now shown at scale in text.

### Gaps
- No study was found that trains any audio model on TTS-rendered deceptive speech and tests it on real lies. Searched: Firecrawl paper index, "deception detection speech dataset generated with text-to-speech or LLM scripted lies" (12 results) and earlier searches in the prior note.
- No study measured synthetic-to-spontaneous transfer for hesitation or latency cues specifically.

---

## Q4. How should a within-speaker "switch" benchmark be built so it teaches neither words nor TTS artefacts?

### Takeaway
Make the label a **change in delivery within one synthetic voice**, hold the words constant across conditions, and include conditions where the words "lie" but the voice does not change, and where the voice changes but nothing is a lie. Draw cue sizes from the real within-speaker studies above, test across synthesisers and voices that the model never saw, and require that a transcript-only model and a "synthesiser fingerprint" model both score at chance. Call the result a cue-change benchmark. Every item here is a design proposal built from the cited findings; none of it has been tested.

### Cited Findings
- **Matched wording is how the real studies kept content out.** Zhang et al. analysed only statements of four fixed kinds ("I'm a Liberal", "I know she's Fascist", tile reports) that occurred as both truths and lies, with truth decided by the hidden game state. VERIFIED (PMC full text, methods), [Zhang et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8836341/)
- **Truth value can be separated from the words.** DeFaBel defines deception as a gap between what is said and what is believed, regardless of factual accuracy, and shows that once this is done text cues vanish. VERIFIED (full text read), [arXiv 2505.13147](https://arxiv.org/abs/2505.13147)
- **Speaker baseline matters, and current models ignore it.** In earnings calls, the correlation between acoustic features and the "unconfident" label fell from 0.195 to 0.032 after centring each feature on the speaker's own mean, meaning the model was using raw values, not change from that speaker's normal. Human raters' correlations did not drop. Asking the model to infer the speaker's baseline from three same-speaker clips raised unconfident-class F1 by only 1.0 to 4.7 points. VERIFIED (arXiv full text read: Tables 5, 6 and 15), [DualEvasion, arXiv 2608.28040](https://arxiv.org/abs/2608.28040)
- **Real liars may show fewer of the stereotyped cues.** VERIFIED (abstract), [Loy et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6634475/)
- **Cue sizes from real speech** are listed in Q2 (latency about +425 ms median, rate about −7%, silent-pause presence ×2.08 and length ×1.76, filled-pause presence ×2.88, pitch about zero). VERIFIED as listed in Q2.
- **Single-generator artefacts are a known weakness** (EmoNet-Voice authors) and developers report synthetic voices collapse onto few codec tokens (Orpheus). VERIFIED (see Q1 and Q3).

### Inferences
The design below follows from the findings; none of it was tested.

1. **What the label is.** Each clip is one designed voice answering a sequence of questions. The label is the time of the *switch* (the first answer after which the delivery parameters change), plus a per-answer "changed / unchanged" tag. The tool learns to find a change point relative to the same voice's earlier answers, which matches the speaker-centred finding above. It is never labelled "lie" in the training target.
2. **Words matched across conditions.** Write a bank of answer sentences. Each sentence appears as a "truth" in some scripts and as a "lie" in others, with truth set by a hidden fact sheet per scenario (as in the board-game study). The same sentence string is rendered under every condition. Fillers ("um") and hedges appear at the same rate in both halves of every script. An LLM may write the sentences, but it must not know which ones will be lies.
3. **Four conditions per scenario, balanced:**
   - A. **Lie with cue change**: after the switch, latency, pausing and rate change by sizes drawn from the Q2 distributions.
   - B. **Lie without cue change** (the "absent" control): the script switches to lying, the voice does not change. A tool that fires here is reading words.
   - C. **Cue change without a lie** (decoy): the same delivery change happens while the speaker stays truthful, for example on a hard question. This blocks the shortcut "change means lie", consistent with Loy 2018.
   - D. **No switch at all**: truthful throughout, same processing.
4. **Planting cues.** Rate through the synthesiser's own control (ZONOS3 `speaking_rate`, Parler description, Qwen3 instruction); latency and extra pauses added after rendering with the splice rules from the earlier note; every clip in every condition goes through the same post-processing with its own gap, so "was edited" is not the label. Vary effect size from zero up to the real-world size, and include sub-threshold sizes, so the benchmark gives a detection curve rather than one number.
5. **Leakage tests that must sit at chance before any result is reported:**
   - a transcript-only classifier (ASR text of each answer) predicting the condition;
   - a classifier on clip-level statistics alone (length, total silence, loudness), as the earlier note's shortcut audits require;
   - a "which synthesiser or voice" probe on the change-point output.
6. **Held-out splits.** Train on one synthesiser and some designed voices, test on a different synthesiser and unseen voices (for example Qwen3-TTS train, VoxCPM2 test). Report the drop, as the earlier note does for synthetic-versus-real.
7. **A small real check.** Record consenting volunteers reading matched truthful and deceptive answers in a game like the social-deduction setting, and report the change-point detector on it separately. Expect a large drop; a null result is a valid finding.
8. **Naming and reporting.** Report "cue-change localisation" accuracy and "real-lie" accuracy as separate numbers. Do not describe the synthetic score as lie detection. The perceived-lie stereotype (rising pitch, slow speech) should be a separate, explicitly labelled test set, not mixed into training.
9. **Licensing of the released set.** Render with Apache or MIT weights only (Q1), keep the generator and voice description in each clip's metadata, and state in the dataset card that all speech is synthetic (also required by StyleTTS 2-style terms if that model is ever used).

### Gaps
- No published switch-point or change-point benchmark for deception in speech was found; the design above is new and untested.
- The real sizes come from two small within-subject studies (n = 19 and n = 14) and a secondary citation of one meta-analysis. They may be inflated (Luke 2019, abstract only) and may not hold in English interviews, high-stakes settings or other languages.
- Whether today's TTS can render a planted rate change without other side effects (for example, changed pitch or voice quality) was not measured.
