# Light mode and a noisy test clip

This guide is for a laptop without a GPU, for example when you build a dictation app and want to see
which audio the speech model used for each word. It runs WAYS in its light mode on a test clip that
you make yourself from a free speech recording, with noise, a long gap and a short burst in known
places.

## 1. Install

```bash
python -m venv ways-env && . ways-env/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu "whatareyousaying @ git+https://github.com/AlveeeRahman/WhatAreYouSaying"
```

The CPU build of PyTorch is enough. The first run downloads whisper-tiny from the Hugging Face Hub,
so it needs internet once.

## 2. Get a speech clip you may share

LibriSpeech is read audiobook speech under CC BY 4.0. Its test-clean set is one archive. Download it,
check it and unpack it:

```bash
curl -LO https://www.openslr.org/resources/12/test-clean.tar.gz
echo "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23  test-clean.tar.gz" | sha256sum -c
tar xzf test-clean.tar.gz
```

Any one file will do. This guide uses `LibriSpeech/test-clean/1089/134686/1089-134686-0000.flac`,
whose text is in `1089-134686.trans.txt` next to it. A clean clip from VoiceBank-DEMAND (also CC BY
4.0) works the same way.

## 3. Make the test clip

```bash
python -m ways.testclip LibriSpeech/test-clean/1089/134686/1089-134686-0000.flac test.wav \
       --snr 20 --gap 12 --fill room --burst 0.4 --seed 8001
```

The script cuts the speech in two at its quietest moment near the middle, so no word is split, and
puts a 12 s gap between the halves. `--fill room` fills the gap with room tone (quiet pink noise) and
`--fill silence` with digital silence. `--burst 0.4` puts a 0.4 s burst of noise in the middle of the
gap, in the manner of a cough or a knock. `--snr 20` adds pink noise over the whole clip, 20 dB below
the speech (`--snr none` adds none). All the noise is generated from `--seed`, so the same command
gives the same file every time.

It writes `test.wav` and `test.json`. The JSON lists where the speech, the gap and the burst lie in
seconds, the settings, and the SHA-256 of the speech file and of the test clip, so you can tell
someone exactly which clip you used.

## 4. Run WAYS in light mode

```bash
ways explain test.wav --light --figure --out out/
```

`--light` uses whisper-tiny on the CPU, 200 ms patches, 4 frequency bands and 8 erased clips per
batch. A flag you give yourself wins over the preset, for example `--light --model openai/whisper-base`
or `--light --bands 8`. With four bands, more word labels share a height, so a crowded light figure is
drawn wider until they fit. The run prints the transcript and one line per token, and writes
`out/test.json`, `out/test.npz` and, with `--figure`, `out/test.png`.

## 5. Read the result

For each token, `top_centre_s` in `out/test.json` is the middle of the patch the token depended on
most. Compare it with the parts in `test.json`:

* A token whose top patch lies in the speech before or after the gap was built from that speech.
* A token whose top patch lies inside the gap, or a word that was never spoken, is what to look at
  closely. The figure draws every token's top patch as a box on the spectrogram, so such a token
  stands out in the quiet stretch.
* The burst shows whether a short loud noise pulls any token towards it.

Then change one thing at a time and run again: `--fill silence`, a longer `--gap`, a lower `--snr`,
or another `--seed`. Because every clip is made the same way from the same speech file, two runs
differ only in what you changed.

## 6. A longer recording

WAYS reads one window of the model at a time, 30 s for Whisper. To look at part of a longer file,
give the stretch:

```bash
ways explain long.wav --light --start 60 --end 90 --prev-text-auto --out out/
```

Every time in the output is then a time in `long.wav`. `--prev-text-auto` first transcribes the audio
before 60 s on its own with Whisper's long-form decoding, and gives that text to the decoder as the
earlier text. It approximates what Whisper had read at that point. A long-form run of the whole file
can hold different text there, because its windows do not start at 60 s.
