<p align="center">
  <img src="docs/images/ways_icon.png" width="180" alt="WhatAreYouSaying: a large ear with a hand cupped behind it and three sound arcs coming in">
</p>
<h1 align="center">WhatAreYouSaying</h1>
<p align="center"><sub>Which audio did the speech model use for each word it wrote, and was that audio clean?</sub></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg" alt="Python 3.12+"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C.svg" alt="PyTorch 2.11"></a>
  <a href="https://github.com/gertelrina/aadd"><img src="https://img.shields.io/badge/AADD-v3.1-191919.svg" alt="AADD v3.1"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/tests-96%20passed-brightgreen.svg" alt="tests: 96 passed"></a>
  <a href="provenance/clean_env_run.log"><img src="https://img.shields.io/badge/clean--env%20run-passed-brightgreen.svg" alt="clean-environment run: passed"></a>
  <a href="#reproducibility"><img src="https://img.shields.io/badge/CI-not%20set%20up%20yet-lightgrey.svg" alt="CI: not set up yet"></a>
</p>
<p align="center">
  <a href="#backends-local-weights-vllm-llamacpp"><img src="https://img.shields.io/badge/backends-Whisper%20%7C%20Moonshine%20%7C%20vLLM%20%7C%20llama.cpp-lightgrey.svg" alt="Backends: Whisper, Moonshine, vLLM, llama.cpp"></a>
  <a href="#100-voxceleb-clips-three-models"><img src="https://img.shields.io/badge/datasets-VoxCeleb%20%7C%20LibriSpeech%20%7C%20VoiceBank--DEMAND-lightgrey.svg" alt="Datasets: VoxCeleb, LibriSpeech, VoiceBank-DEMAND"></a>
</p>

<!-- docs:intro-start -->

A speech-to-text model gets a word wrong and gives you no way to see why. Take one LibriSpeech
sentence whose gold (the human reference transcript) is "munny my iron's twite told pease put it
down to warm", and put two seconds of pink noise at 0 dB over 0.6 to 2.6 s. Three models hear
three different things in that stretch. whisper-tiny writes "clients quite told", whisper-base
"fire and sprite told" and moonshine-base "lions, fight cold", where the gold is "my iron's twite
told". The word error rate hides what happened. whisper-base scores 45 % on the clean recording
and 45 % on the noisy one, because three words it invented in the noise took the place of its
near miss "tried to hold" for "twite told".

WhatAreYouSaying (WAYS) is explainable speech recognition. For every token a model wrote, it
reports which 100 ms of audio in which frequency band the token depended on, and whether that
audio was clean or degraded. On this clip it shows that whisper-base built "fire", "and" and
"sprite" from the noisy stretch itself. Two different readings agree on that: the erasure test puts
93 to 95 % of their evidence on the noise, and the encoder's gradient puts 86 to 90 % there. "told", the one word in that stretch that matches the gold, draws a third of its gradient
from past 2.63 s, where the noise ends and its last syllable is audible.

<p align="center">
  <img src="figures/controlled_noise_deg__2094-142345-0024.png" width="860" alt="A LibriSpeech clip with pink noise inserted at 0.6 to 2.6 s, through the three models: the boxes of the tokens spoken in that window sit inside it">
  <br><sub>The clip through the three models. Colour in the spectrogram is sound energy (orange is loud, pale is quiet) and does not indicate damage. The dashed window is the inserted noise. Each token's top patch is boxed in its colour, and a dashed box and an underlined token mean that the top patch lies on degraded audio. The row title compares that count with chance, the number of tokens times the share of the clip that is degraded. The clean twin, the same recording without the noise, is <code>figures/controlled_noise_clean__2094-142345-0024.png</code>.</sub>
</p>

WAYS answers the question by erasure. It removes one patch of the time-frequency plane, asks the
model again how sure it is of each word it wrote, and keeps the drop. Done for every patch, this
gives each token a map of the audio it leaned on. It needs no training and no labels, costs one
forward pass per patch, and runs on local Whisper and Moonshine weights and on any
OpenAI-compatible speech server such as vLLM or llama.cpp. Three tools package it:

* `sound-token` reports which audio each token used and whether that audio was clean or degraded.
* `aud-cam` reports what the degraded audio does inside the encoder, layer by layer, and with
  `tokens=True` gives each token a gradient map.
* `cross-check` reads every token both ways, by erasure and by the encoder's gradient, and says
  whether the two agree.

<p align="center">
  <img src="figures/cross_check__2094-142345-0024__whisper-base__cross-check.png" width="860" alt="whisper-base on the degraded recording through the cross-check tool: the spectrogram with each token's top erasure patch boxed, dashed when on the noise; one lane per token of gradient saliency with the erasure patch as a tick; and the share of each token's saliency on the noise per encoder layer">
  <br><sub>The <code>cross-check</code> tool on whisper-base. Top, the erasure boxes (dashed on the noise). Middle, the encoder's gradient map per token with the top patch as a tick. Bottom, the share of that gradient map on the noise per layer. A dashed box with a light middle row is a token that reacts when its top patch is erased while its gradient map lies elsewhere. The transcript is held fixed during scoring, so that difference comes from the encoder.</sub>
</p>

One clip shows what the method can separate, and the measured results cover 260 clips and three
models. No model shows a preference for degraded audio on 100 VoxCeleb interviews (noise-focus
ratios 0.93 to 1.04 on the informative clips, every interval containing 1). In 60 LibriSpeech clips
with one known degradation each, the damage raises the share of evidence drawn from the damaged window,
from 0.73 to 0.82 for whisper-base's tokens that drew at least half their evidence from that window
on the clean recording. With real noise switched on
and off in 100 VoiceBank-DEMAND sentences, 78 to 79 % of words keep their evidence on the kind of
audio they were spoken on, against 52 % by chance. The token-by-token reading of the clip above,
with the clean twin as control, is in [docs/ambiguous-clip.md](docs/ambiguous-clip.md).

<!-- docs:intro-end -->

The method combines two prior works. Representation erasure by Li, Monroe and Jurafsky
[[1]](#ref-1) measures what a neural network uses by deleting parts of its input and recording the
change in the likelihood of the correct label. AADD by Arina Gertel [[2]](#ref-2) labels what is
wrong with a recording and where, every 20 ms. The speech models are Whisper [[3]](#ref-3) and
Moonshine [[4]](#ref-4). The reproducibility steps follow two works on re-executable research
[[5]](#ref-5) [[6]](#ref-6) and are summarised under [Reproducibility](#reproducibility). The code
is MIT licensed, and changes are listed in [CHANGELOG.md](CHANGELOG.md).
[WhatAreYouSaying on BuildForPeople](https://buildforpeople.dev/p/ways) is the project page: what
it does, who it is for and how to get it.

**Contributions are welcome.** Open items are a CI workflow, a live vLLM or llama.cpp run, a larger
model, other languages and new tools. They are listed in [docs/help-wanted.md](docs/help-wanted.md),
and [CONTRIBUTING.md](CONTRIBUTING.md) covers setup and tests.

**Contents:** [Install and use](#install-and-use) · [Your own transcript and long recordings](#your-own-transcript-earlier-text-and-long-recordings) · [Word sources](#where-a-words-support-comes-from) · [On a small laptop](#on-a-small-laptop) · [Are You Lying features](#are-you-lying-features-ayl-a-spoken-card-test) · [How it works](#how-it-works) · [What I verified](#what-i-verified) · [100 VoxCeleb clips](#100-voxceleb-clips-three-models) · [Detector backbones](#does-the-detectors-backbone-matter) · [Noise on and off](#real-noise-that-comes-and-goes-voicebank-demand) · [Latent space](#noise-in-the-latent-space) · [The ambiguous clip in depth](docs/ambiguous-clip.md) · [The tool framework](#the-tool-framework-sound-token-aud-cam-and-cross-check) · [The figure](#the-figure-plug-and-play) · [Backends](#backends-local-weights-vllm-llamacpp) · [Reproducibility](#reproducibility) · [Limitations](#limitations-and-future-work) · [Status](#status) · [References](#references) · [Layout](#repository-layout) · [Credits and licence](#credits-and-licence)

<details>
<summary><b>Stats for nerds</b> (the grid, the cost, the data)</summary>

| setting | value |
|---|---|
| patch length | 100 ms |
| frequency bands | 8, mel-spaced, 0 to 8 kHz |
| STFT window | 25 ms Hann, as in Whisper |
| STFT hop | 10 ms |
| patches per VoxCeleb clip, mean | 695 |
| erased clips scored per batch | 64 |

| model | seconds per clip on an RTX 4000 Ada |
|---|---|
| moonshine-base | 4.3 |
| whisper-tiny | 5.5 |
| whisper-base | 9.8 |

| dataset | clips | degradation |
|---|---|---|
| VoxCeleb test slice | 100 | whatever AADD flags |
| LibriSpeech test-clean | 60 | one known 2 s degradation per clip |
| VoiceBank-DEMAND | 100 | real noise switched on and off |

</details>


## Install and use

WAYS is packaged for PyPI as `whatareyousaying`. Install it from GitHub with pip. The package gives
you the `ways` module and the `ways` command.

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu "whatareyousaying @ git+https://github.com/AlveeeRahman/WhatAreYouSaying"   # or /cu128 for an NVIDIA GPU
```

The degradation timeline (`--aadd` and `ways quality`) also needs AADD, which is not on PyPI. WAYS
prints the command that installs it when a command needs it, and `requirements.txt` holds the same
pinned line. Another PyPI project, `ways`, also installs a module called `ways`, so keep the two in
separate environments. To work on the code or re-run the experiments, install from the repository
with the pinned versions:

```bash
git clone https://github.com/AlveeeRahman/WhatAreYouSaying && cd WhatAreYouSaying
python -m venv .venv && . .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt   # or /cpu
pip install --no-deps -e .
pytest tests -q
```

WAYS needs Python 3.12 in any virtual environment. The first call downloads the model from the
Hugging Face Hub and, with `--aadd`, the AADD checkpoint (about 180 MB for v3), so it needs
internet once. Add `--revision <commit>` to pin the model snapshot. A GPU is optional for one clip.
The repository does not assume a home directory or a machine layout. The scripts call whatever
`python` is on the path (or `PY=`), the experiments read a data folder through
`WAYS_DATA=/path/to/it` (layout in `experiments/common.py`), and every path in a provenance file is
written relative to this repository or as `$WAYS_DATA/...`. Re-running the experiments is described
in [docs/reproducibility.md](docs/reproducibility.md#re-running).

```bash
ways explain clip.wav --backend hf-whisper --model openai/whisper-base --aadd --figure --out out/
ways quality clip.wav                      # just the AADD timeline
```

```python
import soundfile as sf
from ways import explain, load_backend
from ways.metrics import token_summary, clip_summary
from ways.quality import Quality

wav, sr = sf.read("clip.wav", dtype="float32")          # 16 kHz mono
att = explain(load_backend("hf-whisper", "openai/whisper-base"), wav)   # delta, rel, flip: [tokens, 8 bands, patches]
probs = Quality("v3").frames(wav)                        # AADD, [frames of 20 ms, 12 classes]
rows = token_summary(att, probs)                         # one dict per token: top patch, band shares, focus ratio
print(clip_summary(att, rows, probs))                    # att.save(path) / Attribution.load(path) keep the arrays
```

### Your own transcript, earlier text and long recordings

A transcript often comes from another tool or has been corrected by hand. Whisper reads a long
recording 30 s at a time, and reads each window with the text it has already written. These options
show which audio the model used in both cases: for a transcript you give, and for one stretch of a
long file read with the text Whisper had read before it.

<p align="center">
  <img src="experiments/results/hallucination/whisper-base__8230-279154_bursts_20s__window2.png" width="860" alt="whisper-base on the 30 s stretch from 22 s of a 65 s recording, scored with its own long-form transcript and its earlier text: the spectrogram in the file's seconds with each word's top patch boxed in its colour, and the end of a pause filled with noise bursts shaded at the start">
  <br><sub>whisper-base on the stretch from 22 s of a 65 s recording made from LibriSpeech sentences, scored with its own long-form transcript and the earlier text it had read. Times are seconds in the file. The shaded start is the end of a 20 s pause filled with noise bursts, and no word has its top patch there. Made by <code>experiments/hallucination_case.py</code>.</sub>
</p>

`--transcript "text"` (or `--transcript-file`) scores the text you give instead of the model's own
transcript. WAYS tokenizes it with the model's tokenizer and holds it fixed in every pass, so you can
ask how a transcript from another tool, or a corrected one, depends on the audio. This needs local
weights (`hf-whisper` or `hf-moonshine`). The `openai-compat` backend only returns text, so it
refuses the option with a message.

`--prev-text "text"` (or `--prev-text-file`) gives Whisper the text that came before the clip, as
the prompt its decoder reads after `<|startofprev|>`. Whisper does this by itself in long recordings,
where each 30 s window is read with the text of the windows before it. The earlier text is used to
transcribe the clip and in every scoring pass, and only the transcript's own tokens are scored. A
long earlier text is shortened from the front, as Whisper shortens it. Moonshine has no input for
earlier text, so WAYS refuses the option there.

`--start` and `--end` score a stretch of a longer file, up to the model's window. Every time in the
output is a time in the original file. `--prev-text-auto` transcribes the audio before `--start` on
its own with Whisper's long-form decoding and uses that text as the earlier text. It approximates
what Whisper had read at that point. A long-form run of the whole file can hold different text there,
because its windows do not start where the stretch starts.

```bash
ways explain clip.wav --transcript "resume the order as before" --out out/
ways explain dictation.wav --start 95 --end 125 --prev-text-auto --figure --out out/
```

In Python the same options are arguments of `explain`: `transcript="..."`, `prev_text="..."`,
`start=` and `end=`. `ways.attribution.prev_text_before(backend, wav, start)` gives the earlier text
for a stretch.

### Where a word's support comes from

`--word-sources` measures, for every word of the transcript, how much its probability depends on the
audio, on the earlier text and on the words the transcript wrote before it in the same window.

<p align="center">
  <img src="figures/word_sources__8230-279154_silence_20s__whisper-large-v3.png" width="860" alt="Bar chart, three bars per word for one window of whisper-large-v3's long-form transcript: the rise in surprisal when the audio, the earlier text or the earlier words are taken away. The spoken words on the left lose up to 13.7 nats without the audio. The two sentences nobody said, on the right, lose at most 3.5 nats without the audio, their opening words In lose 10.7 and 5.3 nats without the earlier text, and almost every word loses several nats without the words before it">
  <br><sub>whisper-large-v3 on a recording made from LibriSpeech sentences with a 20 s silence, the second window of its long-form transcript. The words of the recording lose up to 13.7 nats without the audio. The two sentences on the right, which nobody said, lose at most 3.5 nats without it, and their opening words "In" lose 10.7 and 5.3 nats without the earlier text. Almost every word loses most without the words before it, so the largest bar alone does not tell the two parts apart. Made by <code>experiments/readme_figures.py sources</code> from <code>experiments/results/hallucination/sources__whisper-large-v3.json</code>.</sub>
</p>

WAYS takes each of the three away on its own, keeps the other two as the decoder saw them, and
reports how much more surprising the word becomes, in nats. The audio is replaced by silence, and
the earlier text is deleted. Removing the earlier words scores the word as if it were the first
thing Whisper wrote. A word whose surprisal rises most without the audio depended mostly on the
sound. A word that rises most without the earlier text or the earlier words depended on text the
model had already read or written. Spoken, made-up and copied words are all scored this way, so
their numbers can be compared. The numbers describe what the model relied on, not whether a word was
said. Earlier words also give the decoder its place in the audio, so a spoken word can depend on
them as well.

With earlier text, `--prev-text-map` adds how much each earlier-text token supports each word. The
mode is off unless you ask for it. Apart from the word sources, it adds only the run's settings to the
summary. It needs local weights.
Moonshine has no input for earlier text, so it reports only the audio and the earlier words, and the
`openai-compat` backend refuses the mode with a message.

```bash
ways explain dictation.wav --start 95 --end 125 --prev-text-auto --word-sources --out out/
```

```python
att = explain(load_backend("hf-whisper", "openai/whisper-base"), wav, prev_text="what was said before", word_sources=True)
att.word_sources        # one dict per word: surprisal, d_audio, d_prev_text, d_own_text (nats)
```

`prev_text_map=True` adds the map, and the JSON file gets the same `word_sources` list.

### Long recordings: fallback, exact replay and a whole-file scan

Whisper decodes a long recording in 30 s windows. Each window reads the text of the windows before it,
and a window that fails Whisper's checks is decoded again by sampling at a higher temperature. Three
options follow such a decode window by window (issue #15).

**Temperature fallback.** `ways decode long.wav --fallback --seed 0 --trace-out trace.json` decodes
with Whisper's rule. The temperatures are 0.0, 0.2, 0.4, 0.6, 0.8 and 1.0. A window is decoded again at
the next temperature while its compression ratio is above 2.4 or its average log-probability is below
-1.0. It is skipped as silence when its no-speech probability is above 0.6 and its log-probability is
below -1.0. The decoding is transformers' long-form generate, read window by window. The compression
ratio is the one of OpenAI's whisper, zlib over the text, because the 2.4 threshold is defined on it.
The seed makes the sampling repeatable. Every window is reported: start and end, the temperature it
was kept at, compression ratio, average log-probability, no-speech probability, every attempt, the
prompt ids and the output ids. Without `--fallback` the decode is greedy and gives the same text as
`transcribe_long` on audio longer than 30 s. In Python, `backend.decode_windows(wav, temperature_fallback=True, seed=0)`.

**Exact replay of a window.** `ways explain long.wav --trace trace.json --window 3` scores window 3 of a
decoding trace under teacher forcing. The decoder input is the trace's prompt ids followed by its
output ids, the audio is the window's span, and only the text tokens of the output are scored.
Timestamp tokens stay in the sequence as the decoder saw them and are listed in the JSON file. The
trace schema `ways-trace/1` is described in `ways/trace.py` and in the
[command-line page](docs-src/cli.md). A trace WAYS wrote
itself is in features `"file"` mode. The replay then rebuilds the window's log-mel input from the whole
file, as long-form decoding computed it, and the tests check it against the input the encoder
received. A trace from another decoder is usually in `"window"` mode: the window's audio alone, padded
with silence to 30 s. Its scores are then those of this model in PyTorch on that audio, which can
differ from what another runtime computed. A single-window case file (prompt ids, output ids and the
window's own audio) is read through an adapter. A window given only as text is tokenised by WAYS, and
the output says so.

**A whole-file scan.** `ways scan long.wav` decodes the file (with `--fallback` when asked, or takes
the windows of `--trace`), replays every window and runs word sources on it with its earlier text. It
writes `long_scan.csv` and `long_scan.json`, the words ranked by

```
score = d_prev_text - d_audio      (nats, with d_prev_text = 0 in a window without earlier text)
```

A word scores high when deleting the earlier text costs it more than silencing the audio. The scan is a
reference-free ranking of words to check first. It is not a hallucination detector: a word the speaker
really repeats from earlier can score high, and an invented word that the decoder copied from its own
earlier words in the window need not. Output that long-form decoding threw away and decoded again in
the next window is listed apart and not ranked. Window boundaries follow transformers' long-form
seeking, so a window starts where the previous one's last complete segment ended. In a controlled
test (`tests/test_long_form_models.py`), the earlier text of a constructed recording plants an 8-word
sentence over 8 s of pink noise, and the output writes it before the real speech. The 8 planted words
take the first 8 ranks with whisper-tiny and with whisper-base (precision at 8 of 1.0).

```bash
ways decode long.wav --fallback --seed 0 --trace-out trace.json
ways explain long.wav --trace trace.json --window 2 --word-sources --out out/
ways scan long.wav --trace trace.json --out out/
```

### On a small laptop

On a laptop without a GPU, WAYS can still show which audio a dictation model used for each word. It
uses a coarser grid and the smallest Whisper.

<p align="center">
  <img src="figures/light__1089-134686-0000.png" width="860" alt="Spectrogram of the noisy test clip, speech before and after a 12 s quiet gap with a short burst of noise in it, and whisper-tiny's 40 tokens boxed on the speech, none in the gap or on the burst">
  <br><sub>whisper-tiny in light mode on the CPU, on the test clip of <code>docs/light-mode.md</code>: a LibriSpeech sentence cut in two around a 12 s gap of room tone, a 0.4 s burst of noise in the gap, and pink noise 20 dB below the speech. All 40 tokens take their top patch from the speech, and none from the gap or the burst. Made by <code>experiments/readme_figures.py light</code>.</sub>
</p>

`ways explain clip.wav --light` runs whisper-tiny on the CPU with 200 ms patches, 4 bands and 8
erased clips per batch. A flag you give yourself wins over the preset.
[docs/light-mode.md](docs/light-mode.md) shows how to try it on a noisy test clip made from a free
speech recording.

```bash
python -m ways.testclip LibriSpeech/test-clean/1089/134686/1089-134686-0000.flac test.wav --snr 20 --gap 12 --fill room --burst 0.4 --seed 8001
ways explain test.wav --light --figure --out out/
```

```python
att = explain(load_backend("hf-whisper", "openai/whisper-tiny", device="cpu"), wav, patch_s=0.2, n_bands=4, batch=8)
```

## Are You Lying features: AYL, a spoken card test

AYL ("are you lying") asks one question: does a person's voice or timing change when they are asked about the one
card they picked, compared with the cards they did not pick? Every answer is the same word, "no", so the words never
change and any difference sits in the voice. AYL reports that difference with its uncertainty and never says
whether anyone lied. It keeps audio in memory only and saves nothing.

```sh
pip install "whatareyousaying[ayl] @ git+https://github.com/AlveeeRahman/WhatAreYouSaying@waysV2"
ayl card-test --rounds 20
```

The measures, the scoring and the explanations were checked on audio with a known answer. A pre-registered
audit of a public court dataset found its voice classifier no better than chance and its words classifier a little
better, and the audit's own controls show it could not rule out hidden shortcuts. AYL needs Linux with alsa-utils
for the microphone. The details, the
numbers and the limits are on the [AYL page](docs-src/ayl.md). AYL is a research tool and is not validated for
decisions about people.

## How it works

<p align="center">
  <img src="docs/images/erase_sweep.gif" width="720" alt="Animation: one patch at a time is erased from the example clip's spectrogram, left to right along the lowest pitch band and then along each band above it; for each patch the bars show how much less sure whisper-base became of every word, and the map of the word that reacts most fills in underneath">
  <br><sub>The 376 patches of one clip in the order the code erases them: left to right along the lowest band, then the next band up. Each patch is erased from the original audio and scored on its own. The surprisal of the word "Ron" rises for a few patches near 2.0 s and barely changes for the others.</sub>
</p>

A speech model turns a waveform into tokens. When it gets a word wrong, or gets a hard word right,
I want to know which part of the sound that word depended on, and whether that part was speech or
noise. Attention maps and gradients give only a loose answer. In an earlier study of mine, gradient
x input on whisper-tiny kept 92 % of its ranking after the decoder was re-initialised, which means
it mostly reflected input energy and not the model. Erasure tests the question directly by removing
a piece of audio and measuring what changes in the output.

For each clip WAYS returns three things:

* a map over time and frequency for every token,
* the top patch of every token drawn on the spectrogram, with the transcript below it in the same
  colours,
* a noise-focus ratio per token and per clip. It is the share of a token's evidence in audio that
  AADD flags as degraded, divided by the share of the clip that is flagged. A ratio of 1 means no
  preference.

<p align="center">
  <img src="figures/three_models__id10288_FIxC_PNJNkc_00003.png" width="860" alt="The same clip through whisper-tiny, whisper-base and moonshine-base: for each model the spectrogram with each token's top patch boxed in the token's colour, and the tokens placed on the audio segment they used most">
  <br><sub>One clip through three models. The spectrogram and the AADD strip are the same in every row, and only the boxes and the transcript strip differ. A colour and number identify one token.</sub>
</p>

<p align="center">
  <img src="docs/images/workflow_method.png" width="900" alt="Workflow diagram for one clip, six numbered cards: the audio and its patch grid; erase one patch; ask the model again, with local weights or a server; score each word for each patch; sum it up per word and draw it; AADD rates the same audio">
</p>

Li et al. [[1]](#ref-1) erase one dimension of the input by setting it to zero, then measure the
relative change in the negative log-likelihood of the correct label. For audio the "dimension" is a
patch of the time-frequency plane. With X = STFT(x) in Whisper's analysis settings (window 400
samples, hop 160, Hann, 16 kHz), patch P = (b, t) covers STFT frames [10t, 10t + 10) and the bins of
band b, and erasing it is

$$
\tilde{X}_P = X \odot (1 - \mathbb{1}_P), \qquad x \backslash P = \mathrm{ISTFT}(\tilde{X}_P)
$$

The erased waveform goes to the model through its own front end, so one operator serves Whisper
(log-mel input), Moonshine (raw waveform input) and a remote server (a WAV file over HTTP). With
y = (y₁ … y_K) the model's own greedy transcript and S_k(x) = −log p(y_k | y_<k, x) the surprisal of
token k under teacher forcing, every patch gets three scores from the same forward pass:

$$
\Delta_k(P) = S_k(x \backslash P) - S_k(x), \qquad
r_k(P) = \frac{\Delta_k(P)}{S_k(x)}, \qquad
\mathrm{flip}_k(P) = \big[\arg\max_v p(v \mid y_{<k}, x \backslash P) \neq y_k\big]
$$

Δ is in nats and positive when the patch supported the token. r is Li et al.'s equation 1 with the
sign flipped. flip is their discrete criterion, whether the decision changes. The non-negative mass
m_k(P) = max(Δ_k(P), 0) / Σ max(Δ_k, 0) gives the time profile, the band shares and the top patch
of a token. In the rest of this README a token's evidence means this mass. The noise-focus ratio
compares it with the AADD flags f(t), whose clip mean is f̄:

$$
\mathrm{NFR}_k = \frac{\sum_t \big(\sum_b m_k(b, t)\big)\, f(t)}{\bar{f}}
$$

The figures and tables below use a few more terms:

* A token is one piece of the model's transcript: a word, part of a word or a punctuation mark.
  The figures' row titles call tokens words.
* A token's top patch is the patch that holds the largest share of its evidence. The clip figures
  box it in the token's colour.
* AADD gives every 20 ms frame a probability for each of 12 kinds of degradation. A frame is
  degraded (flagged) when any of the 12 is at or above 0.5, which is AADD's own threshold. The
  damage strip above each clip figure has one row for each kind that reaches 0.5 somewhere in the
  clip and a "max" row, the highest of the 12 probabilities per frame.
* Where the degraded stretch is known, as in the 60 LibriSpeech clips with one known degradation, the figures count against that
  window instead of the detector's flags.
* A clip figure's row title compares the number of tokens whose top patch lies on degraded audio
  with chance, the number of tokens times the share of the clip that is degraded.
* NFR is 1 when a token spreads its evidence without regard to the flags, above 1 when it leans on
  flagged audio and below 1 when it avoids it. It is undefined with no flagged frames and always 1
  when every frame is flagged, so the tables report it on the informative clips, those with 5 to
  95 % of frames flagged, as well as on all clips.
* The gold is the human reference transcript. A clean twin is the same clip without the inserted
  degradation.

<details>
<summary><b>Stats for nerds</b> (the fine print of the operator and the scores)</summary>

* Zeroing coefficients and resynthesising is not exact: the 25 ms windows overlap by 75 %, so the
  new signal's own STFT regains some energy in the patch from the frames and bins around it. WAYS
  applies the projection three times (zero, resynthesise, re-analyse). Measured in Whisper's log-mel
  on three real clips, the patch falls by 33 to 36 dB on average and by at least 17 dB in the worst
  case, below the clip's own 10th-percentile background. Without resynthesis the drop would be
  56 dB. The residual is the cost of resynthesising a waveform, which every backend takes as input. The waveform outside the
  patch's time span by more than 20 ms is unchanged to 1e-5, and only the two patches that share a window edge with P
  lose a little of their own energy (up to about 10 % of P's effect).
* Dividing by S_k(x) is a per-token constant, so every within-token summary is the same from Δ or
  from r. r only matters between tokens and is unstable for tokens the model was nearly certain of
  (S_k ≈ 0), so the summaries use Δ.
* A server that returns only text cannot give S_k. There WAYS re-decodes x\P, aligns the new
  transcript to y word by word with jiwer, and marks each original word that is not inside an
  "equal" alignment chunk. This is the "relative change in evaluation metric" form of erasure from
  the same paper, applied at word level with a value of 0 or 1 per patch.
* Uncertainty is a 10 000-resample bootstrap over clips (seed 8001), and model differences are
  paired on the same clips.

</details>

### Faster scoring with the same scores

Scoring an erased clip needs the model's logits and never its attention weights. Since 0.3.3 the
scoring passes of the Whisper backend use PyTorch's fused scaled-dot-product attention. It evaluates
the same expression, softmax(QKᵀ / √d) V, with the same weights and in the same 32-bit precision,
but it does not build the weight matrix. Transcription keeps the step-by-step attention, because the
token timestamps are read from those weights. The two kernels can differ only in the order of
floating-point operations. Moonshine already used the fused kernel.

I rescored the 100 test-slice clips with the fused kernel and compared them with the saved maps,
which were made with the step-by-step one (`experiments/check_fast_attention.py`):

| model | transcripts unchanged | top patches unchanged | largest score change (nats) | flips that differ | seconds per clip, step-by-step | seconds per clip, fused |
|---|---|---|---|---|---|---|
| whisper-tiny | 100 of 100 | 4 034 of 4 034 | 0.0002 | 5 of 4 259 824 | 7.4 | 5.5 |
| whisper-base | 100 of 100 | 3 267 of 3 267 | 0.0001 | 1 of 3 149 872 | 14.2 | 9.8 |

The fused kernel is 1.36 times faster for whisper-tiny and 1.45 times for whisper-base, and no
clip's noise-focus ratio moves by more than 0.0001.

The six flips that differ are tokens whose two best candidates were tied to within rounding.
`load_backend("hf-whisper", ..., fast_attention=False)` restores the old path. Three faster options
were measured on 12 LibriSpeech clips with known damage and not adopted, because they change the maps: half precision
(3.4x, same top patch, scores off by 0.006 nats), running the encoder without Whisper's 30 s padding
(4x, top patch kept for 83 % of tokens) and the gradient approximation known as attribution patching
(7x, rank correlation 0.30 with true erasure).

## What I verified

Every formula above has a test in `tests/`. The numbers in the table are the values those tests and
the smoke runs measured on the hardware listed under [Reproducibility](#reproducibility).
`make test` runs the CPU checks in under a minute.

I also ran word sources on the three long recordings of the made-up-words experiment
(`experiments/hallucination_case.py`). In its long-form mode, whisper-large-v3 wrote two sentences
nobody said on the recording with a 20 s silence, repeated "the" in a loop on another, and wrote
sentences of the recording again and again on the third. Replaying its long-form decoding gave back
the same transcripts. Without the audio, the median word rises 4.76 nats for spoken words, 0.31 for
the made-up sentences, 0.01 for the loop and -0.00 for the copies. Before the run I fixed one reading:
a word leans on whichever source raises it most. That reading did not separate spoken from made-up
words, because 93 % of the spoken words and 90 % of the made-up ones rise most without the words
before them. The tables are in `experiments/results/hallucination/summary.md`.

<details>
<summary><b>Stats for nerds</b> (every check and its result)</summary>

| check | result |
|---|---|
| ISTFT inverts STFT on a random signal | max error 1e-5 |
| the 8 bands cover 0 to 8 kHz | 201 bins, no gaps |
| a 550 Hz tone erased from band 1 | 19 dB down |
| white noise erased in every band | 12.5 to 19.6 dB down |
| an erased patch in Whisper's log-mel, 200 patches on each of 3 clips | 33 to 36 dB down on average |
| the worst of those patches | 17 dB down |
| a fake model whose surprisal rises 2 nats when one patch is erased | that patch found for both tokens |
| evidence and band shares sum to 1 | exact |
| NFR with evidence spread evenly | exactly 1 |
| NFR with all evidence on the flagged half | exactly 2 |
| teacher-forced surprisal against the generation scores | max difference 6.5e-6 |
| the same clip scored twice | difference 0.0 |
| black-box word-change map against white-box flips | every changed word at or after a flipped token |
| AADD through the Python API against the CLI scan | max difference 5e-5 |
| the figures, with long titles and 40-word transcripts | no overlapping text, same bytes twice |

</details>


## 100 VoxCeleb clips, three models

The three models were run on the same 100 clips, a simple random sample (seed 8001) from a fixed
1 500-clip VoxCeleb test slice. The sample is 862 s of interview audio with human reference
transcripts. Every patch of every clip was erased once per model, which is 695 patches per clip on
average and 69 456 teacher-forced forward passes per model. Brackets are 95 % bootstrap intervals
over clips.

* **The maps are concentrated and differ between models.** A token's top patch carries 30 %
  (whisper-tiny), 26 % (whisper-base) and 31 % (moonshine-base) of its evidence on average, out of
  about 700 patches. whisper-tiny concentrates more than whisper-base (paired difference +0.043
  [+0.029, +0.058]).
* **Whisper's top patches fall close to the token's timestamp.** The median distance from a token's
  top patch to its cross-attention timestamp is 0.12 s for whisper-base (80 % within 0.3 s) and
  0.31 s for whisper-tiny. A check on joined pairs of utterances confirms that the timestamp is
  the start of the token: the last word of the first utterance starts before that utterance ends
  in 23 of 23 pairs for whisper-base and 18 of 20 for whisper-tiny, whose timestamps run about
  0.2 s late (`experiments/check_timestamps.py`).
* **Most of the evidence is in the low bands.** All three models put a quarter of each token's evidence
  in the 0.4 to 0.7 kHz band and 14 to 16 % above 3.6 kHz. Erasing a single patch changes the
  model's choice for a minority of tokens: 45 %, 33 % and 29 % of tokens have at least one such
  patch.
* **No model shows a preference for degraded audio on this data.** The noise-focus ratio is 0.93,
  1.04 and 1.04 on the 22 informative clips, and every interval contains 1. Paired on those clips,
  whisper-tiny's ratio is 0.11 below each of the other two, with intervals that exclude 0, so it
  draws less of its evidence from flagged audio than they do. The flat result reflects the data
  as much as the models. AADD flags 59 % of all frames, every frame in 32 clips and none in 22, so
  the flag varies little within a clip. The two datasets with known damage were added for that reason.
* **Word error rate.** Corpus WER is 0.182 for whisper-base, 0.256 for moonshine-base and 0.383 for
  whisper-tiny.

<details>
<summary><b>Stats for nerds</b> (per model, the band shares, two more clips)</summary>

| model | tokens | corpus WER | top-patch share | tokens with a flip | NFR, informative clips |
|---|---|---|---|---|---|
| whisper-tiny | 4034 | 0.383 | 0.30 | 0.45 | 0.93 |
| whisper-base | 3267 | 0.182 | 0.26 | 0.33 | 1.04 |
| moonshine-base | 4055 | 0.256 | 0.31 | 0.29 | 1.04 |

Share of each token's evidence by frequency band:

| model | 0.0-0.4 kHz | 0.4-0.7 kHz | 0.7-1.1 kHz | 1.1-1.7 kHz | 1.7-2.4 kHz | 2.4-3.6 kHz | 3.6-5.2 kHz | 5.2-8.0 kHz |
|---|---|---|---|---|---|---|---|---|
| whisper-tiny | 0.15 | 0.26 | 0.08 | 0.11 | 0.14 | 0.12 | 0.06 | 0.08 |
| whisper-base | 0.14 | 0.25 | 0.08 | 0.13 | 0.14 | 0.11 | 0.07 | 0.09 |
| moonshine-base | 0.19 | 0.26 | 0.06 | 0.11 | 0.15 | 0.10 | 0.05 | 0.09 |

The 95 % intervals, the per-clip WER and the paired differences between models are in
`experiments/results/comparison.md`. A clip AADD rates clean is
`figures/vox_clean__id10271_gO805KoL2RM_00006.png` (whisper-base and moonshine-base agree on 25 of
26 words). A clip it flags end to end is `figures/vox_degraded__id10295_K1gPy1UKmBE_00007.png` (all
three models get it with one error, and the boxes still sit on the voiced harmonics).

</details>

<p align="center">
  <img src="figures/vox_mixed__id10274_89UnsytX6Y8_00006.png" width="860" alt="A VoxCeleb clip that AADD rates degraded from 1.5 to 3.8 s, through whisper-tiny, whisper-base and moonshine-base: the degraded stretch is a blue band over the spectrogram, words whose evidence sits in it have dashed boxes and underlines, and each row counts them against chance">
  <br><sub>A VoxCeleb clip that AADD flags as degraded from 1.5 to 3.8 s, 43 % of the clip (the blue band). The damage strip on top shows AADD's noise probability and the max row. A dashed box and an underlined token mean that the token's top patch lies on degraded audio, and each row title compares that count with chance. All three models are at or just above chance here.</sub>
</p>

## Does the detector's backbone matter

AADD v3.1 contains a whisper-small encoder, so when it rates the audio that a Whisper model is
explained on, the detector and the model share a family. To check that the result does not depend
on this, I built two more detectors with AADD's own recipe and head
(`experiments/train_detectors.py`), one on the whisper-base encoder and one on the Moonshine
encoder. Each was trained on LibriSpeech dev-clean in under three minutes (validation frame AUC
0.982 and 0.967). The attribution maps are the same in this check. Only the flags that the
noise-focus ratio is computed against change.

<p align="center">
  <img src="figures/detector_backbones.png" width="860" alt="Two panels: how often each of the three detectors flags frames inside and outside the known damaged window on the 60 LibriSpeech clips, and the noise-focus ratio of each speech-to-text model under each detector on the 100 VoxCeleb clips with 95 percent intervals">
</p>

* On the 60 LibriSpeech clips, where the damaged 2 s is known, AADD's own detector is the best of the
  three (92 % of frames flagged inside the window, 12 % outside). The whisper-base detector is
  close (83.5 % and 17.5 %, which the figure rounds to 84 % and 18 %) and the Moonshine detector is
  the weakest (74 % and 20 %).
* Under the two detectors that find the damage, every model's noise-focus ratio is at 1 with an
  interval that contains 1. Sharing the Whisper family does not produce a preference for degraded
  audio.
* Under the weakest detector the ratios drop to 0.84 to 0.90, because a detector that misplaces the
  damage flags frames the models do not depend on. The figure calls this drop a detector floor: it
  comes from the detector's misplaced flags, and the attribution maps are the same as under the other
  detectors. The measure is only as reliable as the detector, so the main claim rests on the two
  datasets with known damage.

<details>
<summary><b>Stats for nerds</b> (the detectors, and the ratio under each of five)</summary>

How often each detector flags the 60 LibriSpeech clips with known damage:

| detector | parameters | flagged inside the damaged 2 s | flagged outside | right class inside |
|---|---|---|---|---|
| AADD v3.1 (whisper-small) | 88.6 M | 0.92 | 0.12 | 0.91 |
| whisper-base detector | 21.0 M | 0.835 | 0.175 | 0.77 |
| moonshine-base detector | 21.0 M | 0.74 | 0.20 | 0.58 |

Mean noise-focus ratio on the VoxCeleb clips that each detector leaves informative:

| detector | informative clips | whisper-tiny | whisper-base | moonshine-base |
|---|---|---|---|---|
| AADD v3.1 (whisper-small) | 22 | 0.93 | 1.04 | 1.04 |
| whisper-base detector | 65 | 1.01 | 1.03 | 1.02 |
| moonshine-base detector | 67 | 0.84 | 0.90 | 0.86 |
| AADD v3-lite (CRNN) | 17 | 1.04 | 1.00 | 1.00 |
| AADD v2 (EfficientNet-B0) | 46 | 0.94 | 0.94 | 0.93 |

The intervals are in `experiments/results/detector_backbones.md`. Both extra detectors were trained
with AADD's event sampler, coloured noise and a crowd of other speakers for noise, synthetic room
responses for reverb, 4 000 steps of 12 windows each, never on test-clean (which the 60 LibriSpeech clips
use).

</details>

## Real noise that comes and goes: VoiceBank-DEMAND

This dataset tests whether each word's evidence stays with the word when noise comes and goes
inside a sentence. It is the VoiceBank-DEMAND test set [[7]](#ref-7), CC BY 4.0, downloaded from
Edinburgh DataShare with the archives' SHA-256 checked in `experiments/demand.py`. It holds VCTK
sentences from two speakers, each released clean and with one real DEMAND recording (bus, cafe,
living room, office, public square) mixed in at 2.5 to 17.5 dB, sample-aligned. I cut each sentence
into 4 to 7 segments and took each segment from the clean or the noisy twin in a random pattern
with at least two noisy runs and two clean runs. A sentence then reads, for example, noisy, clean,
noisy, clean, clean, noisy, with real noise and known boundaries. There are 100 clips (seed 8001)
in three conditions each: clean, noisy throughout, and on and off. The reference position of a word
is whisper-base's word timestamp on the clean recording, matched to each model's words by string
alignment.

<p align="center">
  <img src="figures/demand_tracking.png" width="860" alt="Two panels: share of words whose evidence sits on the right kind of audio and in the right segment, per model with intervals and chance lines; and dumbbells of evidence mass in noisy audio for words spoken in noise versus clean, plus AADD flags in noisy versus clean segments and the word error rates per condition">
</p>

* The evidence stays with the word. 78 to 79 % of words have their evidence on the same kind of
  audio they were spoken on (chance 52 %), and 74 to 76 % in the segment they were spoken in
  (chance 23 %), for all three models. Intervals are in `experiments/results/demand/summary.md`.
* Words spoken in noise draw on the noise, and words spoken in clean audio do not. A word
  spoken in noise draws about 70 % of its evidence from the noisy segments. A word spoken in clean
  audio draws 36 to 37 %, below the 51 % of the clip that is noisy.
* AADD detects the pattern with blurred boundaries. It flags no frame of the clean recordings
  and 69 % of frames when the noise runs throughout. On the on-and-off clips it flags 77 % of the
  noisy frames but also 42 % of the clean ones, and it merges 2.4 noisy runs per clip into 1.5
  spans. The counts here therefore use the known boundaries, and the VoxCeleb flags should be read
  as coarse.
* Word error rate is barely affected. WER on the on-and-off clips is 0.09 for the Whisper
  models and 0.05 for moonshine-base, within 0.02 of clean. Each model ran under a 30 minute cap
  (24, 12 and 2 minutes).

<p align="center">
  <img src="figures/demand_alt__p257_003.png" width="860" alt="VoiceBank-DEMAND sentence p257_003 with bus noise switched on and off, through the three models: the dashed windows mark the noisy segments and the boxes of the words spoken inside them sit inside them">
  <br><sub>p257_003, bus noise at 7.5 dB in the pattern noisy, clean, noisy, clean, clean, clean, noisy (dashed). The row titles count against the known windows. The same sentence with the noise throughout is <code>figures/demand_noisy__p257_003.png</code>.</sub>
</p>

## Noise in the latent space

The attribution shows which audio each word used. The latent view measures what the degraded audio
does to the model's internal representation, layer by layer (`ways/latent.py`, `ways aud-cam`). It
has two parts.

Spill-over erases the degraded stretch D with the same operator and runs the encoder on the
original and on the erased audio. For layer l and 20 ms frame t the relative shift is
‖h_l(x)[t] − h_l(x \ D)[t]‖ / ‖h_l(x)[t]‖, the distance the frame's representation moves divided
by its own size, so it has no unit. The shift inside is its mean over the frames of D, where it has
to move. The spill-over is its mean over the clean frames outside D. A layer that kept clean speech
separate from the noise would show no spill-over.

Grad-CAM per layer is the gradient of the transcript's summed surprisal with respect to every
encoder layer, pooled over time as in Grad-CAM. Its CAM focus is the share of a layer's Grad-CAM on
degraded frames divided by the share of the clip that is degraded, the same ratio as the
noise-focus ratio, so 1 means no preference. Every layer is shown because AADD [[2]](#ref-2) weights
all encoder layers in its own recipe, and the figure labels Grad-CAM a hint next to the spill-over.

<p align="center">
  <img src="figures/latent__whisper-base__id10274_89UnsytX6Y8_00006.png" width="860" alt="whisper-base on the partly degraded clip: damage rows, spectrogram with the degraded band and the loudness line, Grad-CAM per encoder layer, the spill-over per layer under erasure of the degraded stretch, and the per-layer summary">
  <br><sub>whisper-base on the partly degraded clip. Inside the noise (the boxed stretch) every layer moves when the noise is erased. Outside it, the clean frames move more the deeper the layer, which shows the noise affecting the representation of clean speech. The Moonshine twin is <code>figures/latent__moonshine-base__id10274_89UnsytX6Y8_00006.png</code>.</sub>
</p>

Over the 60 LibriSpeech clips with known damage the spill-over outside the window grows with depth in every model:
whisper-tiny from 0.00 at the input to 0.19 at its top layer, whisper-base from 0.00 to 0.20,
moonshine-base from 0.12 to 0.29. Moonshine's input embedding already moves outside the window
because its encoder applies a GroupNorm with a single group right after its convolutions, which
normalises over the whole clip. The Grad-CAM focus on the degraded stretch stays between 0.8 and
1.2 in every layer of every model but one, and its correlation with loudness is weak. The gradients
therefore do not single out loud or degraded frames, whereas the representation shift does. The
spill-over is the encoder's doing and not the feature extractor's: with Whisper's log-mel floor
held at the original clip's value, it changes by at most 0.002 at any layer
(`experiments/check_spillover_frontend.py`).

<details>
<summary><b>Stats for nerds</b> (whisper-base per layer on the 60 LibriSpeech clips)</summary>

| layer | spill-over outside | shift inside | CAM focus on degraded | rank correlation of CAM with loudness |
|---|---|---|---|---|
| 0 | 0.00 | 0.35 | 0.98 | -0.05 |
| 1 | 0.04 | 0.49 | 0.89 | 0.00 |
| 2 | 0.06 | 0.51 | 0.82 | -0.03 |
| 3 | 0.09 | 0.66 | 0.85 | -0.12 |
| 4 | 0.13 | 1.42 | 0.99 | -0.02 |
| 5 | 0.15 | 1.29 | 0.85 | -0.03 |
| 6 | 0.20 | 1.01 | 1.08 | -0.02 |

The one exception on CAM focus is Moonshine's layer 3 on the VoxCeleb clips (1.6). No loudness
correlation has an interval edge beyond 0.35. Tables for every model with intervals, on the VoxCeleb
clips and the LibriSpeech clips: `experiments/results/latent/<model>/summary.md`.

</details>


## The tool framework: sound-token, aud-cam and cross-check

A WAYS tool answers one question about one clip. It has a name, a one-line summary, a JSON schema
and a `run(wav, sr, **kwargs)` that returns a `ToolResult`. Three tools ship with the package:

* `sound-token` reports which audio each token used and whether that audio was clean or degraded.
* `aud-cam` reports what the degraded audio does inside the encoder, layer by layer, and with
  `tokens=True` gives each token a gradient map: gradient times activation per 20 ms frame and
  layer, which is Grad-CAM without the pooling over time.
* `cross-check` reports which tokens are on degraded audio under the erasure test and under the
  encoder's gradient, and whether the two agree.

Everything else goes through the registry in `ways.tools`. `ways tools` lists what is registered,
every tool is a CLI subcommand, `schemas()` hands the tools to a language model, and
`call(name, audio=...)` runs one by name. A package of your own adds a tool by registering a `Tool`
under the `ways.tools` entry-point group ([docs/tools.md](docs/tools.md),
[CONTRIBUTING.md](CONTRIBUTING.md)).

```bash
ways tools                       # sound-token  any backend  ...  /  aud-cam  white-box  ...  /  cross-check  white-box  ...
ways sound-token clip.wav --backend hf-whisper=openai/whisper-base --backend hf-moonshine=UsefulSensors/moonshine-base --aadd --out out/clip
ways aud-cam     clip.wav --backend hf-whisper=openai/whisper-base --aadd --granular --out out/clip
ways cross-check clip.wav --backend hf-whisper=openai/whisper-base --window 0.6 2.6 --out out/clip
```

`sound-token` writes `out/clip__sound-token.png` and an SVG twin. `aud-cam` writes
`out/clip__aud-cam.png`, with `--granular` the Grad-CAM lane, the spill-over lane and the
per-layer summary as their own figures, and with `--tokens` a gradient saliency per token (one
backward pass each) with its own figure and per-token summary. `cross-check` writes
`out/clip__cross-check.png`. All three print the `ToolResult` as JSON.

<p align="center">
  <img src="figures/tool_aud_cam__vox_mixed__whisper-base__spillover.png" width="920" alt="aud-cam granular: spill-over per layer, whisper-base">
</p>

```python
from ways.tools import sound_token, aud_cam, call, schemas

res = sound_token(wav, sr, backends=[("hf-whisper", "openai/whisper-base")], aadd=True, out="out/clip",
                  text={"title": "my clip", "caption": "my caption"})    # any heading or sentence of the figure
res.summary["models"][0]["focus_ratio_mean"], res.figure, res.data["attributions"]
res = aud_cam(wav, sr, backend=("hf-whisper", "openai/whisper-base"), window=(1.5, 3.8), out="out/clip", granular=True, tokens=True)
res.summary["per_layer"][-1]["shift_out"], res.figures["spillover"], res.summary["per_token"], res.figures["tokens"]
tools = schemas()                                  # OpenAI function shape; rename parameters to input_schema for Anthropic
call("aud-cam", audio="clip.wav", aadd=True, out="out/clip", granular=True).to_json()
```

`cross-check` runs the comparison behind the clip at the top of this README for any clip and any
white-box model. Give it a known damaged window, or `--aadd` for the detector's flags:

```bash
ways cross-check clip.wav --backend hf-whisper=openai/whisper-base --window 0.63 2.63 --reference "what was said" --out out/clip
ways cross-check clip.wav --backend hf-moonshine=UsefulSensors/moonshine-base --aadd --out out/clip
```

```python
from ways.tools import cross_check
from ways.tools.cross_check import table
res = cross_check(wav, sr, backend=("hf-whisper", "openai/whisper-base"), window=(0.63, 2.63), out="out/clip")
res.summary["on_degraded"]          # {'n_erase': 7, 'n_grad': 5, 'n_both': 5}
print(table(res, only_degraded=True))
```

`aud-cam` and `cross-check` need a white-box backend because they read the encoder. `sound-token`
also works through `openai-compat` with the black-box word-change map.

## The figure, plug and play

Every clip figure in this repository comes from one self-contained file, `ways/figure.py` (numpy
and matplotlib only). Copy it into any Python project and call it with your own audio, your own
degradation detector and your own attribution method.

```python
from ways.figure import ways_figure

ways_figure(
    wav, 16000,                               # mono waveform, any length
    quality=probs, quality_hop=0.02,          # any detector: [frames, classes] probabilities, seconds per frame
    quality_classes=["noise", "music", "reverb"],
    models=[{"name": "my-asr", "tokens": ["hello", "world"],
             "top": [(2, 14), (3, 20)],       # per word: (band, time index) of the audio patch it used most
             "patch_s": 0.1, "n_bands": 8, "wer": 0.1}],
    window=None,                              # or known damaged spans, counted against instead of the detector
    text={"title": "my clip", "x_time": "seconds", "caption": "my own caption"},   # any heading, axis name or sentence
    style={"width_in": 10, "font_size": 11},  # colours, fonts, sizes
    out="my_clip.png")                        # PNG at 300 dpi plus an SVG twin
```

Three rules are enforced in code:

* **Every string is data.** Headings, lane titles, axis names, verdict sentences and the caption
  are fields of `FigureText` and `LatentText`, and colours and sizes are fields of `FigureStyle`.
* **Text never overlaps.** Labels are placed from measured text widths. After drawing, every text
  box is checked against every other and against the page edge, and the function raises
  `LayoutError` instead of writing a bad figure.
* **The same inputs give the same bytes.** The font is bundled, the SVG hash salt is fixed and the
  metadata carries no dates. A test compares the SHA-256 of two runs.

## Backends: local weights, vLLM, llama.cpp

| backend | reached how | score | tested against |
|---|---|---|---|
| `hf-whisper` | transformers, in process | Δ, r, flip | whisper-tiny, whisper-base, 100 clips each |
| `hf-moonshine` | transformers, in process | Δ, r, flip | moonshine-base, 100 clips |
| `openai-compat` | HTTP, `/v1/audio/transcriptions` or `/v1/chat/completions` with `input_audio` | word changed, 0/1 | `tests/mock_server.py` (answers both routes with whisper-tiny) |

```bash
vllm serve openai/whisper-large-v3 --port 8000
ways explain clip.wav --backend openai-compat --route transcriptions --base-url http://localhost:8000/v1 \
     --model openai/whisper-large-v3 --patch 0.2 --bands 4 --out out/
```

The black-box path costs one request per patch, so the example uses a coarser grid. I have
not run a live vLLM or llama.cpp server for this repository. The client is the official `openai`
package and the request shapes are the ones both servers document ([docs/backends.md](docs/backends.md)).

## Reproducibility

<p align="center">
  <img src="docs/images/workflow_reproducibility.png" width="900" alt="Diagram, five numbered cards in a row: fixed hashed inputs; pinned claims (dependencies, weights, seeds); provenance written by the code; the clean-room test; real hardware. Below them a red dashed box with what the 2026 study measured and what the clean-room test caught in this repository">
</p>

The five steps come from Sciunits [[5]](#ref-5), which packages code, data and the recorded run
together, and from the 2026 study of dependency gaps in AI-generated code [[6]](#ref-6), which
measures what a project claims against what loads when it runs. In that study only 68.3 % of
AI-generated projects ran out of the box in a clean environment, and the packages that loaded
outnumbered the declared ones 13.5 times on average. Each step is a file in this
repository, named on its card. The card on the clean-room test shows an earlier count (15 claimed packages and
83 versions locked). The current logs, listed under Stats for nerds, record 16 and 84. The full checklist is [docs/reproducibility.md](docs/reproducibility.md)
and the audit against the paper is [docs/reproducibility_audit.md](docs/reproducibility_audit.md).
Everything in `experiments/results/` ran on one NVIDIA RTX 4000 Ada (20 GB), Ubuntu, Python
3.12.3, torch 2.11.0+cu128, transformers 5.5.4. Continuous integration is not set up yet. The
commands a workflow would run are `make test` and `make lint`.

<details>
<summary><b>Stats for nerds</b> (how the results were made, step by step)</summary>

<p align="center">
  <img src="docs/images/workflow_experiments.png" width="900" alt="Workflow diagram of the experiments, six numbered cards: 100 VoxCeleb clips from a hashed test slice; 60 LibriSpeech clips with known damage; three models over every patch; every run writes provenance.json; statistics; the clean-room test, with the dependency gap it caught in red">
  <br><sub>The diagram covers the first two datasets. Since then the VoiceBank-DEMAND set, the CPU test suite (now 86 checks) and two more detectors (five in all) were added. The bullets below give the current state. "Dr Malik's group" on the diagram is the group behind references [5] and [6].</sub>
</p>

* The 100 clips are `default_rng(8001).choice(1500, 100, replace=False)` on a test slice with a
  recorded sha256, disjoint from the development and held-out slices (the script asserts it). The
  LibriSpeech set and the VoiceBank-DEMAND archives are hashed the same way.
* `requirements.txt` pins every version. AADD is pinned to a git commit because it is not on PyPI.
  An earlier version of the file listed `aadd==3.1.0`, which is not on PyPI, and the clean-environment run caught it. Model weights are
  pinned to Hugging Face snapshot commits (`experiments/common.py`).
* Every model pass writes `provenance.json` with the git commit and whether the tree was clean,
  Python, torch and CUDA versions, the GPU, input hashes, model commits, seeds, the claimed
  dependency list and the runtime dependency list, plus the difference between the two. The records
  of the runs behind the current numbers were removed in 0.3.2 because they no longer described
  those runs. The next run of each script writes a new one.
* `scripts/reproduce_clean_env.sh` builds a fresh venv, installs only `requirements.txt`, runs the
  tests, imports every third-party module the code uses, and records what loaded. It passed for
  both torch builds. CPU: 86 tests, 16 claimed packages, 61 distributions loaded, 84 versions in
  `provenance/requirements-lock.txt`. CUDA 12.8 on the GPU above: 96 tests, 64 loaded, 103 versions
  in `provenance/requirements-lock-cu128.txt`. The comparison of the original path with 0.4.1 runs
  on its own (`make test-default-path`).

</details>

## Limitations and future work

* Erasure lowers a patch by tens of decibels, not to zero.
* The scores describe what the model wrote, which is not always what was said.
* The degradation detector is itself a model, and its boundaries are approximate.
* The gradient views are saliency maps. The per-token comparison with erasure is a single clip.
* Word error rate uses a simple text normaliser.
* The results cover three small English models and 260 short clips. No live server run yet.

## Status

* Done (1.0.0): operator, three backends, scores, summaries, AADD context, the figure system, the
  latent view, the tool framework with three registered tools and plug-in discovery, the per-token
  gradient view and the ambiguous-clip experiment, tests, the three datasets through three models,
  the detector-backbone check, clean-environment run, provenance, scoring a given transcript,
  Whisper's earlier text, stretches of long recordings, word sources, the light mode and its test
  clip, and packaging for PyPI as `whatareyousaying`.
* Next: a CI workflow once Actions minutes are available (the test command is fixed), a live vLLM
  transcription run, a larger model on the same clips. Each is open to contributors in
  [docs/help-wanted.md](docs/help-wanted.md).

## References

<a id="ref-1"></a>[1] J. Li, W. Monroe, and D. Jurafsky, "Understanding neural networks through representation erasure," *arXiv:1612.08220*, Dec. 2016. [arXiv](https://arxiv.org/abs/1612.08220)

<a id="ref-2"></a>[2] A. Gertel, "AADD: Automatic Audio Degradation Detection," software, version 3.1.0, 2026, MIT licence. [GitHub](https://github.com/gertelrina/aadd) · [doi:10.5281/zenodo.24352878](https://doi.org/10.5281/zenodo.24352878)

<a id="ref-3"></a>[3] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust speech recognition via large-scale weak supervision," in *Proc. ICML*, 2023. [arXiv](https://arxiv.org/abs/2212.04356)

<a id="ref-4"></a>[4] N. Jeffries, E. King, M. Kudlur, G. Nicholson, J. Wang, and P. Warden, "Moonshine: Speech recognition for live transcription and voice commands," *arXiv:2410.15608*, 2024. [arXiv](https://arxiv.org/abs/2410.15608)

<a id="ref-5"></a>[5] D. H. Ton That, G. Fils, Z. Yuan, and T. Malik, "Sciunits: Reusable research objects," in *Proc. IEEE 13th Int. Conf. on e-Science*, 2017. [arXiv](https://arxiv.org/abs/1707.05731)

<a id="ref-6"></a>[6] B. P. Vangala, A. Adibifar, A. Gehani, and T. Malik, "AI-generated code is not reproducible (yet): An empirical study of dependency gaps in LLM-based coding agents," *arXiv:2512.22387*, v3, Mar. 2026. [arXiv](https://arxiv.org/abs/2512.22387)

<a id="ref-7"></a>[7] C. Valentini-Botinhao, "Noisy speech database for training speech enhancement algorithms and TTS models," University of Edinburgh, School of Informatics, Centre for Speech Technology Research, 2017, CC BY 4.0. [DataShare](https://datashare.ed.ac.uk/handle/10283/2791). Speech from the CSTR VCTK corpus, noise from DEMAND (J. Thiemann, N. Ito, and E. Vincent, 2013).



## Repository layout

<details>
<summary><b>Stats for nerds</b> (every folder and what it holds)</summary>

| Path | What it holds |
|---|---|
| `ways/erasure.py` | the STFT patch grid and the erasure operator |
| `ways/attribution.py` | `explain()`: Δ, r and flip per token and patch; the black-box word-change map |
| `ways/sources.py` | word sources: per word, the rise in surprisal when the audio, the earlier text or the words before it are taken away |
| `ways/backends/` | `hf_whisper.py`, `hf_moonshine.py`, `openai_compat.py` (vLLM, llama.cpp) |
| `ways/quality.py` | AADD wrapper, flagged mask, degraded intervals. AADD is imported only here, with an install message when it is missing |
| `ways/testclip.py` | `python -m ways.testclip`: a noisy test clip with a gap and a burst, from a clean speech clip and a seed |
| `ways/metrics.py` | token and clip summaries, noise-focus ratio, WER, bootstrap |
| `ways/figure.py` | the clip figure, the latent figure, the granular aud-cam lanes, the per-token figure and the cross-check figure, self-contained: text and style as data, overlap and page-edge check, repeatable bytes |
| `ways/latent.py` | spill-over under erasure, Grad-CAM per encoder layer, the per-token gradient map |
| `ways/plots.py` | the method, comparison and controlled-summary figures |
| `ways/provenance.py` | the provenance manifest (claimed and runtime dependencies, hashes, model commits, public paths) |
| `ways/tools/` | the tool framework: `base.py` (Tool, ToolResult), `registry.py` (register, get, schemas, entry-point discovery), `sound_token.py`, `aud_cam.py`, `cross_check.py` |
| `ways/trace.py` | decoding traces (`ways-trace/1`), the single-window case adapter and exact window replay |
| `ways/scan.py` | `ways scan`: word sources over every long-form window, words ranked by `d_prev_text - d_audio` |
| `ways/cli.py` | `ways sound-token`, `ways aud-cam`, `ways cross-check`, `ways explain` (with `--transcript`, `--prev-text`, `--start`, `--end`, `--light`, `--word-sources`, `--trace`, `--window`), `ways decode`, `ways scan`, `ways latent`, `ways quality` |
| `tests/` | operator, formula, figure and tool checks; mock OpenAI-compatible server and the HTTP test, and the comparison of the original path with 0.4.1 (`make test-default-path`) |
| `experiments/` | sample selection, the three-model runs, the detector runs, the controlled LibriSpeech set (`controlled.py`), the VoiceBank-DEMAND set (`demand.py`), the latent runs, made-up words in long pauses (`hallucination_case.py`), the README's word sources and light-mode figures (`readme_figures.py`); `common.py` holds the data-folder layout and the pinned model revisions |
| `experiments/results/` | per-clip rows, per-token tables, summaries, provenance (npz maps are not committed) |
| `figures/` | most figures in this README, with an SVG twin where WAYS draws them |
| `docs/` | backends, reproducibility checklist and audit, the light-mode guide, the PyPI page (`pypi.md`); `docs/images/`: the icon, the workflow figures and the two charts (sources in `src/`, rendered by `render.py`), the GIFs. `docs/dev/` holds the 1.0.0 build report |
| `provenance/` | clean-environment run logs, runtime dependency sets and lock files, for the CPU and the CUDA 12.8 torch builds |
| `scripts/reproduce_clean_env.sh` | the clean-environment execution test |
| `Makefile`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff` | day-to-day targets, release notes, how to add a tool, what the code does with the network, how to cite |

</details>

## Credits and licence

WhatAreYouSaying is released under the MIT licence (see `LICENSE`). AADD [[2]](#ref-2) is MIT and
keeps its licence. Whisper weights are Apache-2.0, Moonshine weights MIT, transformers Apache-2.0.
The VoxCeleb audio and transcripts used in `experiments/` are not part of this repository. Only
clip ids, per-clip and per-token numbers, and figures are. LibriSpeech and VoiceBank-DEMAND are
CC BY 4.0.

More about what it does and why: the [project page](https://buildforpeople.dev/p/ways), the
[full documentation](https://buildforpeople.dev/docs/whatareyousaying/) and
[a plain-English guide to the method](https://buildforpeople.dev/articles/whatareyousaying-explainable-speech-recognition),
all on BuildForPeople.

Made by [Mr Pirate](https://buildforpeople.dev).
