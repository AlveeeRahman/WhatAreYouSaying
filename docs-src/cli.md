# Command line

Installing the package adds the `ways` command. Every command and option below is read from `ways/cli.py`, and `ways --help` or `ways <command> --help` prints the same list. Audio of any sample rate is read with soundfile, mixed to mono and resampled to 16 kHz.

## ways explain

Per-token erasure attribution for one clip.

```sh
ways explain clip.wav --backend hf-whisper --model openai/whisper-base --aadd --figure --out out/
ways explain clip.wav --backend hf-moonshine --model UsefulSensors/moonshine-base --out out/
ways explain clip.wav --backend openai-compat --base-url http://localhost:8000/v1 --model openai/whisper-large-v3 --out out/
ways explain clip.wav --transcript "the words you want scored" --prev-text "what was said before" --out out/
ways explain long.wav --start 120 --end 150 --prev-text-auto --out out/
ways explain clip.wav --light --out out/
ways explain clip.wav --prev-text "what was said before" --word-sources --out out/
ways explain long.wav --trace trace.json --window 3 --word-sources --out out/
```

| option | default | meaning |
|---|---|---|
| `audio` | | the clip to explain |
| `--backend` | `hf-whisper` | `hf-whisper`, `hf-moonshine` or `openai-compat` |
| `--model` | the backend's default | the model id, for example `openai/whisper-base` |
| `--revision` | latest | the Hugging Face commit of the model, for `hf-*` backends |
| `--base-url` | `http://localhost:8000/v1` | the server, for `openai-compat` |
| `--route` | `transcriptions` | `transcriptions` or `chat`, for `openai-compat` |
| `--patch` | `0.1` | patch length in seconds, a multiple of 0.01 |
| `--bands` | `8` | number of frequency bands |
| `--batch` | `64` | erased patches scored per forward pass |
| `--light` | off | the small-laptop preset: whisper-tiny on the CPU, `--patch 0.2 --bands 4 --batch 8`. A flag you give wins. With `--figure`, a crowded figure is drawn wider until its word labels fit |
| `--transcript` | the model's own | score this text, tokenized with the model's tokenizer and held fixed (white-box backends) |
| `--transcript-file` | | the same, read from a UTF-8 text file |
| `--prev-text` | none | earlier text the decoder reads before the transcript, as the prompt Whisper's decoder reads before a window (`hf-whisper`). Only the transcript is scored |
| `--prev-text-file` | | the same, read from a UTF-8 text file |
| `--prev-text-auto` | off | take the earlier text from the audio before `--start`, transcribed on its own with Whisper's long-form decoding (`hf-whisper`) |
| `--start` | | score the stretch of the file from this second |
| `--end` | `--start` plus the model's window | score the stretch to this second. Every time in the output is a time in the file |
| `--word-sources` | off | per word, how much more surprising it becomes (nats) when the audio, the earlier text or the words before it in the window are taken away, one at a time (`hf-whisper`, `hf-moonshine`) |
| `--prev-text-map` | off | with `--word-sources` and earlier text: per word, the same for each earlier-text token. The full map is in the npz file |
| `--trace` | | a decoding trace (`ways-trace/1` or a single-window case, see below): score one of its windows exactly (`hf-whisper`). It gives the span, the earlier text and the transcript, so it cannot be used with `--transcript`, `--prev-text`, `--prev-text-auto`, `--start` or `--end` |
| `--window` | `0` for a trace of one window | with `--trace`: the window to score, counted from 0 |
| `--aadd` | off | also run AADD and report the noise-focus ratio |
| `--aadd-model` | `v3` | the AADD checkpoint |
| `--figure` | off | also draw the clip figure |
| `--out` | `ways_out` | the output folder |
| `-v`, `--verbose` | off | print progress |

It prints the clip summary as JSON, the transcript, and one line per token: its index, the text piece, the centre of its top patch in seconds, the top band, that patch's share of the evidence and the noise-focus ratio. In the output folder it writes:

| file | contents |
|---|---|
| `<clip>.npz` | the attribution arrays, which `Attribution.load` reads back. With `--start` or `--end` the name is `<clip>_<start>-<end>s` |
| `<clip>.json` | the clip summary and one row per token. With `--word-sources`, also a `word_sources` list: each word with its surprisal and `d_audio`, `d_prev_text` and `d_own_text`, the rise in nats when that source is taken away |
| `<clip>_aadd.npy` | the AADD frames, with `--aadd` |
| `<clip>.png` | the figure, with `--figure` |

With `--trace`, the files are named `<clip>_window<N>` and the JSON file also holds a `replay` block: the
window's span, the trace's format and features mode, whether the prompt and the output came from ids
or from text (and which of them WAYS tokenised), the number of decoder inputs before the first output
token, the model that decoded and the model that scores, and every timestamp token of the output with
its position and its time in the file.

### Decoding traces

A trace records what a Whisper decoder read and wrote in each long-form window. WAYS writes and reads
the schema `ways-trace/1`:

```json
{
  "schema": "ways-trace/1",
  "model": "openai/whisper-base",
  "audio": "long.wav",
  "audio_start_s": 0.0,
  "features": "file",
  "decoding": {"temperature_fallback": true, "seed": 0},
  "windows": [
    {"start_s": 0.0, "end_s": 30.0, "prompt_ids": [50258, 50259, 50359], "output_ids": [50364, 440, 50414], "temperature": 0.0}
  ]
}
```

| key | meaning |
|---|---|
| `schema` | always `ways-trace/1`. Another value is refused |
| `model`, `audio`, `decoding` | optional notes: the model that decoded, the file, the settings |
| `audio_sha256` | optional: the SHA-256 of the file's 16 kHz float32 samples, which `ways decode` and `ways scan` record. When it is there, a replay on other audio is refused |
| `audio_start_s` | where the audio file given to WAYS starts on the trace's time line, default 0 |
| `features` | `file`: the window's log-mel input is cut from the whole file's, as transformers' long-form decoding computes it (traces WAYS writes). `window`, the default: the window's audio alone, padded with silence to 30 s |
| `windows[].start_s`, `end_s` | the audio the window covers, at most 30 s |
| `windows[].prompt_ids` | every decoder input before the first output token: an optional `<\|startofprev\|>` block with the earlier text, then `<\|startoftranscript\|>` and the start tokens |
| `windows[].output_ids` | what the decoder wrote, timestamp tokens included, with or without the end token |
| `windows[].prompt_text`, `output_text` | text instead of ids, for a decoder that logs only text. WAYS tokenises it, keeps the last 223 earlier-text tokens as Whisper does, and says so in its output. Ids win when both are given |
| `windows[].temperature` | the window's decoding temperature, optional |
| `windows[].timestamps` | with `prompt_text`: whether the start tokens are in timestamp mode. Without it, WAYS uses timestamp mode when the output ids hold timestamp tokens |

Ids are scored as they are. Other keys of a window (`compression_ratio`, `avg_logprob`,
`no_speech_prob`, `kept`, `skipped`, `segments`, `attempts`) are kept as they are. A trace that is not
valid is refused with the reason: a missing or other schema, no windows, a window with no audio or
longer than 30 s, ids that are not a list of integers, a window with no output, or prompt ids whose
special tokens do not fit the scoring model.

A single-window case file is also read. It holds one window: top-level `prompt_ids` and `output_ids`
(JSON lists, or strings that hold a JSON list), optional `window_in_session_s` `[start, end]`,
`temperature`, `model` and `decoding`, and `earlier_text` or `output_text` when there are no ids. Its
audio file is the window itself. The adapter reads it as a `window` mode trace of one window that
starts where the audio starts and ends where the audio ends.

## ways decode

Long-form decoding of a whole file with Whisper, every window reported, optionally with Whisper's
temperature fallback.

```sh
ways decode long.wav --model openai/whisper-base --trace-out trace.json
ways decode long.wav --fallback --seed 0 --trace-out trace.json
```

| option | default | meaning |
|---|---|---|
| `audio` | | the file |
| `--model` | `openai/whisper-base` | the Whisper model |
| `--revision` | latest | the Hugging Face commit of the model |
| `--trace` | | print the windows of this trace instead of decoding |
| `--fallback` | off | Whisper's temperature fallback: 0.0, 0.2, 0.4, 0.6, 0.8 and 1.0 in turn. Without it the decode is greedy |
| `--seed` | | seed of the fallback's sampling, so the same seed gives the same output |
| `--beam-size` | | beam search of this width for every attempt at temperature 0, as faster-whisper (default 5) and OpenAI's whisper decode. Without it the temperature-0 attempts are greedy |
| `--compression-ratio-threshold` | `2.4` | with `--fallback`: decode again when the compression ratio (zlib over the text) is above this |
| `--logprob-threshold` | `-1.0` | with `--fallback`: decode again when the average log-probability is below this |
| `--no-speech-threshold` | `0.6` | with `--fallback`: skip the window as silence when its no-speech probability is above this and its log-probability is below the log-probability threshold |
| `--trace-out` | | write the windows as a `ways-trace/1` file |

It prints one line per window (start, end, temperature, compression ratio, average log-probability,
no-speech probability, and whether it was skipped), then the text. The no-speech probability is only
computed with `--fallback`.

## ways scan

Word sources for every long-form window of a file, and the words ranked by how much more their
probability rests on the earlier text than on the audio.

```sh
ways scan long.wav --out out/
ways scan long.wav --fallback --seed 0 --trace-out trace.json --out out/
ways scan long.wav --trace trace.json --out out/
```

It takes the options of `ways decode`, and:

| option | default | meaning |
|---|---|---|
| `--top` | `20` | ranked words to print. The files hold all of them |
| `--out` | `ways_out` | the output folder |
| `-v`, `--verbose` | off | print progress |

Each window is replayed exactly, as `ways explain --trace` does, and `word_sources` measures each word's
`d_audio` and `d_prev_text`. The score of a word is `d_prev_text - d_audio` in nats, with `d_prev_text`
taken as 0 in a window without earlier text, and the words are ranked from the highest score down. It
writes:

| file | contents |
|---|---|
| `<file>_scan.csv` | one row per ranked word: rank, window, word, start and end (the timestamp tokens around it), score, `d_audio`, `d_prev_text`, `d_own_text`, surprisal, the window's temperature |
| `<file>_scan.json` | the same words, the definition of the score, the model, the trace's features mode and decoding settings, one note per window, and the words long-form decoding threw away (decoded again in the next window), which are not ranked |

The ranking needs no reference transcript and does not decide whether a word is wrong. It is a list of
words to check first, not a hallucination detector.

## python -m ways.testclip

A noisy test clip made from a clean speech clip, the same way every time: the speech cut in two at
its quietest moment, a gap between the halves filled with room tone or silence, a burst of noise in
the gap, and pink noise over the whole clip. [Light mode and a noisy test clip](light-mode.md) walks
through it.

```sh
python -m ways.testclip speech.flac test.wav --snr 20 --gap 12 --fill room --burst 0.4 --seed 8001
```

| option | default | meaning |
|---|---|---|
| `speech` | | a clean speech clip, mixed to mono and resampled to 16 kHz |
| `out` | | the clip to write. The manifest goes next to it as `.json` |
| `--seed` | `8001` | seed of all the generated noise |
| `--snr` | `20` | pink noise over the whole clip, dB below the speech, or `none` |
| `--gap` | `12` | seconds of gap in the middle of the speech |
| `--fill` | `room` | `room` (room tone) or `silence` |
| `--room-db` | `-30` | room tone level against the speech, dB |
| `--burst` | `0.4` | seconds of burst in the middle of the gap, `0` for none |
| `--burst-db` | `6` | burst level against the speech, dB |

## ways latent

Per-layer Grad-CAM and spill-over when the degraded audio is erased. It needs a white-box backend, and either `--aadd` or `--window`, since without a degraded stretch there is nothing to erase.

```sh
ways latent clip.wav --backend hf-whisper --model openai/whisper-base --aadd --figure --out out/
ways latent clip.wav --window 1.2 2.0 --out out/
```

| option | default | meaning |
|---|---|---|
| `audio` | | the clip |
| `--backend` | `hf-whisper` | `hf-whisper` or `hf-moonshine` |
| `--model` | the backend's default | the model id |
| `--revision` | latest | the Hugging Face commit of the model |
| `--aadd` | off | erase the stretches AADD flags |
| `--aadd-model` | `v3` | the AADD checkpoint |
| `--window START_S END_S` | | erase this stretch instead of AADD's flags |
| `--figure` | off | also draw the latent figure |
| `--out` | `ways_out` | the output folder |

It prints one line per encoder layer with the spill-over outside the erased stretch, the shift inside it, the CAM focus and the correlation with loudness. It writes `<clip>_latent.npz`, `<clip>_latent.json`, and `<clip>_latent.png` with `--figure`.

## ways sound-token, ways aud-cam, ways cross-check

Each registered tool is also a command. The three that ship with WAYS:

| command | question it answers | backends |
|---|---|---|
| `ways sound-token` | which audio each word of the transcript used, by erasing the audio patch by patch | any, one or several |
| `ways aud-cam` | what degraded audio does to the model's encoder, layer by layer | white-box |
| `ways cross-check` | the tokens on degraded audio under both readings, the erasure test and the encoder's gradient map | white-box |

```sh
ways sound-token clip.wav --backend hf-whisper=openai/whisper-base --backend hf-moonshine=UsefulSensors/moonshine-base --aadd --out out/clip
ways aud-cam clip.wav --backend hf-whisper=openai/whisper-base --aadd --granular --out out/clip
ways cross-check clip.wav --backend hf-whisper=openai/whisper-base --aadd --reference "the human transcript" --out out/clip
```

| option | meaning |
|---|---|
| `audio` | the clip |
| `--backend KIND=MODEL` | for example `hf-whisper=openai/whisper-base`; repeat it for a tool that takes several backends; default `hf-whisper=openai/whisper-base` |
| `--aadd` | run AADD v3 to find the degraded audio |
| `--window START_S END_S` | a known damaged span instead of AADD's flags |
| `--reference TEXT` | a human transcript, to report the word error rate (`sound-token`, `cross-check`) |
| `--granular` | also write each lane as its own figure (`aud-cam`) |
| `--tokens` | also compute Grad-CAM per token (`aud-cam`) |
| `--title TEXT` | the figure's title |
| `--out PREFIX` | where the result goes, default `ways_out/clip` |

Each prints its result as JSON. [The tool framework](tools.md) explains the tools and how to register a new one, which then appears as a command too.

## ways tools

```sh
ways tools            # each tool's name, whether it needs a white-box backend, and its summary
ways tools --schema   # the function-calling schemas of every tool, as JSON
```

## ways quality

The AADD degradation timeline for one clip, in frames of 20 ms.

```sh
ways quality clip.wav
ways quality clip.wav --aadd-model v3 --out clip_aadd.npy
```

It prints how many frames were flagged at a probability of 0.5 or more, then each flagged stretch with its class, start, end and peak probability. `--out` also saves the frame probabilities as a NumPy file.
