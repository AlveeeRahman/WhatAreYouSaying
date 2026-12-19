# One ambiguous clip, read in depth

This page is the full reading of the clip that opens the [README](../README.md). It is LibriSpeech
2094-142345-0024 with pink noise at 0 dB inserted over 0.6 to 2.6 s. The gold, the human reference
transcript, is "munny my iron's twite told pease put it down to warm". The clean twin is the same
recording without the inserted noise.

The clip is ambiguous: the three models write different words for the same noisy two seconds.
Inside the noise whisper-tiny writes "clients quite told", whisper-base "fire and sprite told" and
moonshine-base "lions, fight cold", where the gold is "my iron's twite told".

## Terms on this page

* A token is one piece of a model's transcript: a word, part of a word or a punctuation mark. The
  figures' row titles call tokens words.
* A token's evidence is its share of positive erasure mass per patch (the README's
  [How it works](../README.md#how-it-works)). Its top patch is the patch with the largest share,
  the box or tick the figures draw for it.
* The gradient map of a token is gradient times activation per 20 ms frame at each encoder layer,
  one backward pass per token (`aud-cam` with `tokens=True`). It is Grad-CAM without the pooling
  over time. Tables call it "grad x act". "Grad-CAM" in a table is the pooled version.
* The reading column of a per-token table combines the two methods at the top encoder layer. It
  is "degraded" when at least half of both the erasure mass and the gradient map lie on the noise,
  "clean" when less than half of both do, "split" when the two disagree, and "diffuse" when the
  gradient map is wider than 1 s (its effective width, exp(entropy) frames times 20 ms). The
  "lowest share over layers" column does not enter the reading.

## Erasure and gradient, three models

The sound-token figure places each token by its top patch and counts the tokens on the noise. The
figure below shows the same clip and the same three models through `aud-cam` with `tokens=True`.
Each token's gradient map is drawn in grey, and the erasure test's top patch is a tick in the
token's colour. The script is `experiments/ambiguous_case.py`, which also runs the clean twin.

<p align="center">
  <img src="../figures/controlled_noise_audcam__2094-142345-0024.png" width="860" alt="The aud-cam counterpart of the sound-token figure: the degraded spectrogram, then for whisper-tiny, whisper-base and moonshine-base one lane per token with its gradient map in grey and the erasure test's top patch as a coloured tick, the noisy window boxed">
  <br><sub>This figure counts a token as on the noise when at least half of its erasure mass, or of its gradient map at the top layer, lies there. That rule gives 5, 9 and 9 tokens by erasure, 4, 5 and 7 by the gradient map and 4, 5 and 7 by both, for whisper-tiny, whisper-base and moonshine-base. The bullets below and the cross-check tool place a token by its top patch alone, which gives 5, 7 and 8 by erasure and 4, 5 and 6 by both. A grey row spread across the clip is a token whose gradient map has no single stretch of audio it depends on.</sub>
</p>

* Both methods place the words of the noisy stretch on the noise. "clients quite told", "fire
  and sprite told" and "lions, fight" carry 93 to 95 % of their erasure mass and 57 to 90 % of
  their gradient mass on the noise. Of the tokens the gradient map places on the noise, the erasure
  test places 4 of 4 there for whisper-tiny, 5 of 5 for whisper-base and 6 of 7 for moonshine-base.
  The exception is moonshine's "cold", whose top patch lies 20 ms past the end of the
  window with 59 % of its mass inside.
* The erasure test places more tokens on the noise than the gradient map does, 5, 7 and 8
  against 4, 5 and 7. The additional tokens are "Money" in both Whisper models (92 to 98 % of its
  erasure mass on the noise, 44 to 46 % of its gradient mass), whisper-base's "it" (62 % against
  11 %) and moonshine's "M" and final full stop. These tokens react when the noise is erased, but
  their encoder gradient lies elsewhere. The scores use a fixed transcript prefix, so the
  difference arises in the encoder: erasure measures the effect of a finite change to the input,
  which the encoder spreads over frames, and the gradient measures local sensitivity at each frame.
* The models differ in how wide their gradient maps are. whisper-base's maps are 0.5 to 0.8 s
  wide, whisper-tiny's 0.8 to 1.1 s and moonshine-base's 1.2 to 1.6 s. In all three the gradient
  maps follow the spoken order (rank correlation 0.86 to 0.94 with the token index). The erasure
  placement does too, except where it places "it" in the noise for whisper-base.

## Why the word error rate changed, and why it did not for whisper-base

The clean and the degraded transcript of each model are aligned to the gold, and every word is
placed at its top patch (`experiments/ambiguous_wer.py`, from the saved attributions). The counts
in this figure are by word against the gold: "right on the noisy stretch" counts words whose top
patch lies inside 0.6 to 2.6 s and that match the gold there. The section on five tokens further
down counts only the tokens that stand for the gold words of the noisy stretch, "munny my iron's
twite told". On the degraded recording whisper-base's "it", which belongs to "put it down", also
has its top patch in the window, so the figure counts 2 of 6 right where that section counts 1 of 5.

<p align="center">
  <img src="../figures/controlled_noise_wer__2094-142345-0024.png" width="860" alt="For each of the three models two rows of words, the clean and the degraded transcript, each word placed at its top patch, green when it matches the gold and red when not; the noisy two seconds are a blue band">
  <br><sub>Filled green marks a word that is right at its place in the sentence. A red outline marks a substitution or an insertion.</sub>
</p>

* The error rate changes only through the noisy two seconds. After the noise, "put it down to
  warm" is right in all six transcripts and the dialect word "pease" is wrong in all six, and the
  shared words keep their evidence within 0 to 200 ms. Inside the noise the words change in every
  model: whisper-tiny goes from "my iron's tright" to "clients quite", whisper-base from "my iron's
  tried to hold" to "fire and sprite told", moonshine-base from "my earns, Trite" to "lions, fight".
* The window words draw more of their evidence from the noise. Their erasure mass inside the
  window rises from 0.71 to 0.76 on the clean recording to 0.88 to 0.90 on the degraded one. The
  words outside the window are at 0.20 to 0.36. The section below tests whether the
  new words depend on the noisy audio itself.
* whisper-base stays at 45 % WER with different errors. On the clean recording its five errors
  are near misses on the dialect ("Money" for "munny", "tried to hold" for "twite told", "Please"
  for "pease"). On the degraded one they are the same two dialect words plus three invented words
  in the noise. The rate is unchanged because one kind of error replaced another, which the rate
  alone does not show.

<details>
<summary><b>Stats for nerds</b> (the clean and the degraded recording per model)</summary>

| model | recording | WER | words on the noisy stretch | right there | words outside it | right outside | evidence in the noise, words on the stretch | evidence in the noise, words outside |
|---|---|---|---|---|---|---|---|---|
| whisper-tiny | clean | 27 % | 4 | 2 | 7 | 6 | 0.76 | 0.21 |
| whisper-tiny | degraded | 45 % | 4 | 1 | 6 | 5 | 0.89 | 0.20 |
| whisper-base | clean | 45 % | 4 | 2 | 8 | 5 | 0.72 | 0.23 |
| whisper-base | degraded | 45 % | 6 | 2 | 5 | 4 | 0.88 | 0.26 |
| moonshine-base | clean | 36 % | 4 | 1 | 7 | 6 | 0.71 | 0.21 |
| moonshine-base | degraded | 55 % | 3 | 0 | 7 | 5 | 0.90 | 0.36 |

Words "on the noisy stretch" are those whose top patch lies inside 0.6 to 2.6 s on that recording.
"told" moves in or out of the window between the two recordings, which is why the outside counts
differ. Evidence in the noise is the mean share of a word's erasure mass inside the window.

</details>

## Five tokens in the noise: erasure and encoder gradient compared

**Setting.** On the degraded recording whisper-base writes five tokens in the noisy stretch,
"Money", "fire", "and", "sprite", "told", where the gold has "munny my iron's twite told". One of
the five is right. On the clean recording the same stretch gives "Money", "my", "iron's", "tried",
"to", "hold", with two of six right ("my" and "iron's", per `experiments/results/ambiguous/wer_words.csv`). The question is which audio each token depended on: the
noise, the speech under it, or audio elsewhere in the clip. The erasure test alone does not settle
this. It measures how a token's surprisal responds when a patch is removed, and the encoder spreads
that change over frames, so a token can react to a patch it is not localised on. The encoder's
gradient for the same token is a second measurement of where the dependence lies.

**Reading 1, erasure (sound-token).** Each token's top patch (100 ms x band) and the share
of its erasure mass inside the noisy 0.6 to 2.6 s.

| token | gold at that place | patch (s) | band (0 = lowest of 8) | erasure mass on the noise |
|---|---|---|---|---|
| Money | munny | 0.75 | 5 | 0.98 |
| fire | my iron's | 1.55 | 1 | 0.93 |
| and | | 1.85 | 0 | 0.94 |
| sprite | twite | 2.25 | 4 | 0.95 |
| told | told | 2.55 | 1 | 0.95 |

All five are on the noise with 93 to 98 % of their mass, and the three invented words lie within
0.2 s of the patches their clean-recording counterparts use ("my" 1.35 s, "iron's" 1.65 and 1.85 s,
"tried" 2.15 s). The erasure test shows that the words depend on what lies under those patches. It
cannot separate the noise from the speech under it, and it does not distinguish "told", which is
right, from "fire", which is not. These patches are the ones the sound-token figure in the README draws, and
a second run of the tool returned the same five.

**Reading 2, the encoder's gradient (aud-cam, `tokens=True`).** For the same tokens, where the
per-frame gradient map sits at the top encoder layer, how wide it is, how much of it lies on the
noise, and the lowest that share gets over the seven encoder states (the embedding output, numbered
0, and the six transformer layers).

| token | gradient centre (s) | width (s) | share on the noise, top layer | lowest share over layers | reading |
|---|---|---|---|---|---|
| Money | 2.21 | 1.05 | 0.46 | 0.46 | diffuse |
| fire | 1.61 | 0.70 | 0.88 | 0.64 | degraded |
| and | 2.11 | 0.78 | 0.86 | 0.62 | degraded |
| sprite | 1.91 | 0.57 | 0.90 | 0.60 | degraded |
| told | 2.26 | 0.69 | 0.70 | 0.39 | degraded |

<p align="center">
  <img src="../figures/cross_check__2094-142345-0024__whisper-base__cross-check.png" width="860" alt="whisper-base on the degraded recording through the cross-check tool: the spectrogram with each token's top patch boxed, dashed when on the noise; one lane per token of gradient saliency with the erasure patch as a tick; and the share of each token's saliency on the noise per encoder layer">
  <br><sub>The <code>cross-check</code> tool on whisper-base: the two readings of every token in one figure. Top, the erasure boxes (dashed on the noise). Middle, the encoder's gradient per token with the erasure patch as a tick. Bottom, the share of that gradient on the noise per layer. A dashed box with a light middle row is a token that reacts when its top patch is erased while its gradient map lies elsewhere. The transcript is held fixed during scoring, so that difference comes from the encoder, as the bullets on the three-model figure explain.</sub>
</p>

**Interpretation.**

1. Both methods localise the three invented words on the noise. "fire", "and", "sprite" keep 86
   to 90 % of their gradient on the noise at the top layer and never fall below 0.60 at any layer,
   in maps 0.6 to 0.8 s wide, centred within 0.35 s of their erasure patch. Both methods therefore
   attribute these words to the noisy audio itself. The other two models write different words for
   the same two seconds ("clients quite" for whisper-tiny, "lions, fight" for moonshine-base),
   which is consistent with the signal being ambiguous there.
2. The one correct word has gradient outside the noise. "told" is the only window token whose
   gradient share falls below 0.4 (0.39 at layer 3), and it ends at 0.70. A third of its gradient
   lies past 2.63 s, where the noise ends and the last syllable is audible. The erasure test places
   it on the noise like the others (0.95), so only the gradient separates it. For moonshine-base
   the same patch gives "cold", and its gradient stays inside the noise (0.63 at the top layer,
   centred at 2.09 s).
3. The two methods place "Money" differently. Its erasure mass is on the noise (0.98, top patch
   at 0.75 s), but its gradient is diffuse (1.05 s wide, 0.46 on the noise at every layer, centred
   at 2.2 s). It stands for the dialect word "munny", and the model writes "Money" on the clean
   recording too, so the noise is not what makes it wrong.
4. The count depends on the method. The sound-token figure in the README counts 7 of 14 tokens on degraded
   audio against 5 expected by chance. Requiring both methods to agree gives 5 of 14, the comma and
   the four content words. The two additional tokens, "it" and "Money", have their erasure evidence
   on the noise and their gradient elsewhere. Across the three models the erasure test agrees with
   the gradient map on 4 of 4, 5 of 5 and 6 of 7 tokens and adds one or two erasure-only tokens
   each time.
5. The clean recording serves as the control. After the noise, "put", "down", "to", "warm" keep
   the same erasure patch on both recordings (0 ms moved), and their gradient share on the noise
   falls from 0.3 to 0.6 at the input embedding to 0.1 to 0.2 at the top layer. At deeper layers
   the gradient for these words is concentrated on their own clean frames.

These are observations on one clip and three models. They show what the comparison can separate,
and they are not a general result about noisy speech.

The same comparison for any clip and any white-box model is one command:

```bash
ways cross-check clip.wav --backend hf-whisper=openai/whisper-base --window 0.63 2.63 --reference "what was said" --out out/clip
ways cross-check clip.wav --backend hf-moonshine=UsefulSensors/moonshine-base --aadd --out out/clip     # the detector's flags instead of a window
```

```python
from ways.tools import cross_check
from ways.tools.cross_check import table
res = cross_check(wav, sr, backend=("hf-whisper", "openai/whisper-base"), window=(0.63, 2.63), out="out/clip")
res.summary["on_degraded"]          # {'n_erase': 7, 'n_grad': 5, 'n_both': 5}
print(table(res, only_degraded=True))
```

<details>
<summary><b>Stats for nerds</b> (the three placements, every token under both readings, the clean-recording control)</summary>

Three ways of placing each token in time. The tokens are in spoken order, so a rank correlation near 1 between token order and placed time means the placement follows the speech. Width is the median width of a token's map at the top layer.

| model | recording | method | rank correlation with spoken order | median width (s) | tokens placed in the window |
|---|---|---|---|---|---|
| whisper-tiny | degraded | erasure | 0.99 | 0.10 | 38% |
| whisper-tiny | degraded | gradient map | 0.86 | 0.87 | 46% |
| whisper-tiny | degraded | Grad-CAM (pooled over time) | -0.30 | 1.78 | 54% |
| whisper-base | degraded | erasure | 0.85 | 0.10 | 50% |
| whisper-base | degraded | gradient map | 0.89 | 0.73 | 50% |
| whisper-base | degraded | Grad-CAM (pooled over time) | -0.35 | 1.76 | 64% |
| moonshine-base | degraded | erasure | 0.64 | 0.10 | 50% |
| moonshine-base | degraded | gradient map | 0.94 | 1.22 | 50% |
| moonshine-base | degraded | Grad-CAM (pooled over time) | 0.46 | 2.58 | 25% |
| whisper-tiny | clean | erasure | 0.98 | 0.10 | 47% |
| whisper-tiny | clean | gradient map | 0.90 | 0.65 | 59% |
| whisper-tiny | clean | Grad-CAM (pooled over time) | -0.25 | 1.53 | 41% |
| whisper-base | clean | erasure | 0.99 | 0.10 | 44% |
| whisper-base | clean | gradient map | 0.93 | 0.67 | 50% |
| whisper-base | clean | Grad-CAM (pooled over time) | 0.16 | 1.21 | 62% |
| moonshine-base | clean | erasure | 0.98 | 0.10 | 44% |
| moonshine-base | clean | gradient map | 0.94 | 1.18 | 56% |
| moonshine-base | clean | Grad-CAM (pooled over time) | -0.03 | 2.43 | 44% |

Every token under both readings on the degraded recording, from the cross-check tool. "Share on the noise" is the share of the token's erasure mass, or of its gradient map at the top layer, inside 0.6 to 2.6 s.

whisper-tiny wrote 'Money, clients quite told. Please put it down to warm.'

| token | erasure top patch (s) | erasure share on the noise | gradient centre (s) | gradient share on the noise | reading |
|---|---|---|---|---|---|
| Money | 0.75 | 0.92 | 1.53 | 0.44 | split |
| , | 0.95 | 0.93 | 1.76 | 0.79 | degraded |
| clients | 1.55 | 0.95 | 1.74 | 0.84 | degraded |
| quite | 2.25 | 0.93 | 2.13 | 0.76 | diffuse |
| told | 2.45 | 0.93 | 2.29 | 0.64 | diffuse |
| . | 2.75 | 0.47 | 2.28 | 0.38 | clean |
| Please | 3.45 | 0.09 | 3.25 | 0.08 | clean |
| put | 3.75 | 0.36 | 3.37 | 0.13 | clean |
| it | 3.95 | 0.25 | 2.79 | 0.27 | clean |
| down | 3.95 | 0.03 | 3.51 | 0.10 | clean |
| to | 4.35 | 0.13 | 3.30 | 0.18 | diffuse |
| warm | 4.65 | 0.11 | 3.77 | 0.11 | clean |
| . | 4.45 | 0.48 | 3.03 | 0.24 | diffuse |

Tokens on the noise: 5 by erasure (top patch inside the window), 4 by the gradient map (at least half of it inside), 4 by both.

whisper-base wrote 'Money, fire and sprite told. Please put it down to warm.'

| token | erasure top patch (s) | erasure share on the noise | gradient centre (s) | gradient share on the noise | reading |
|---|---|---|---|---|---|
| Money | 0.75 | 0.98 | 2.21 | 0.46 | diffuse |
| , | 1.85 | 0.91 | 1.89 | 0.89 | degraded |
| fire | 1.55 | 0.93 | 1.61 | 0.88 | degraded |
| and | 1.85 | 0.94 | 2.11 | 0.86 | degraded |
| sprite | 2.25 | 0.95 | 1.91 | 0.90 | degraded |
| told | 2.55 | 0.95 | 2.26 | 0.70 | degraded |
| . | 2.65 | 0.69 | 2.57 | 0.26 | diffuse |
| Please | 3.45 | 0.14 | 3.36 | 0.11 | clean |
| put | 3.65 | 0.42 | 3.48 | 0.09 | clean |
| it | 1.55 | 0.62 | 3.33 | 0.11 | split |
| down | 3.95 | 0.29 | 3.63 | 0.08 | clean |
| to | 4.35 | 0.04 | 3.03 | 0.18 | clean |
| warm | 4.55 | 0.07 | 3.65 | 0.22 | clean |
| . | 4.55 | 0.61 | 4.01 | 0.12 | diffuse |

Tokens on the noise: 7 by erasure (top patch inside the window), 5 by the gradient map (at least half of it inside), 5 by both.

moonshine-base wrote 'Money, lions, fight cold. These put it down to warm.'

| token | erasure top patch (s) | erasure share on the noise | gradient centre (s) | gradient share on the noise | reading |
|---|---|---|---|---|---|
| M | 0.85 | 0.85 | 1.47 | 0.14 | diffuse |
| oney | 0.95 | 0.97 | 1.67 | 0.67 | diffuse |
| , | 1.15 | 0.85 | 2.23 | 0.69 | diffuse |
| l | 1.95 | 0.87 | 2.06 | 0.69 | diffuse |
| ions | 1.85 | 0.94 | 2.37 | 0.73 | diffuse |
| , | 2.25 | 0.73 | 2.02 | 0.74 | diffuse |
| fight | 2.25 | 0.93 | 2.37 | 0.57 | diffuse |
| cold | 2.65 | 0.59 | 2.09 | 0.63 | degraded |
| . | 2.65 | 0.42 | 2.87 | 0.18 | diffuse |
| These | 3.45 | 0.09 | 3.71 | 0.05 | diffuse |
| put | 3.75 | 0.08 | 3.59 | 0.06 | clean |
| it | 3.75 | 0.44 | 3.57 | 0.04 | clean |
| down | 3.95 | 0.43 | 3.76 | 0.03 | clean |
| to | 4.35 | 0.29 | 3.74 | 0.04 | clean |
| warm | 4.35 | 0.07 | 4.01 | 0.09 | diffuse |
| . | 0.65 | 0.58 | 4.38 | 0.06 | diffuse |

Tokens on the noise: 8 by erasure (top patch inside the window), 7 by the gradient map (at least half of it inside), 6 by both.

The clean recording as control. Tokens that appear in both transcripts of a model, and how far each method moved them between the clean and the degraded recording. After the noise the audio is identical, so these anchors should stay put.

| model | token | erasure moved (ms) | gradient map moved (ms) |
|---|---|---|---|
| whisper-tiny | Money | -200 | +208 |
| whisper-tiny | told | -200 | -217 |
| whisper-tiny | Please | +0 | +33 |
| whisper-tiny | put | +0 | +145 |
| whisper-tiny | it | +0 | -132 |
| whisper-tiny | down | +0 | -44 |
| whisper-tiny | to | +0 | +235 |
| whisper-tiny | warm | +300 | -128 |
| whisper-base | Money | -200 | +562 |
| whisper-base | , | +300 | +5 |
| whisper-base | Please | +100 | +116 |
| whisper-base | put | +0 | +182 |
| whisper-base | it | -2200 | +143 |
| whisper-base | down | +0 | +164 |
| whisper-base | warm | +200 | -50 |
| moonshine-base | M | -700 | -24 |
| moonshine-base | oney | +200 | +578 |
| moonshine-base | These | +100 | +217 |
| moonshine-base | put | +0 | +157 |
| moonshine-base | it | +0 | +145 |
| moonshine-base | down | +0 | +387 |
| moonshine-base | to | +0 | +422 |
| moonshine-base | warm | +0 | -63 |

</details>
