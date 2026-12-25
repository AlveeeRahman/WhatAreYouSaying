# WhatAreYouSaying (WAYS)

Which audio did the speech model use for each word it wrote, and was that audio clean?

WhatAreYouSaying is explainable speech recognition. For every token a model wrote, it reports which
100 ms of audio in which frequency band the token depended on, and whether that audio was clean or
degraded. It removes one patch of the time-frequency plane at a time, asks the model again how sure it
is of each word, and keeps the drop. It needs no training and no labels, and it runs on local Whisper
and Moonshine weights and on any OpenAI-compatible speech server such as vLLM or llama.cpp.

![A LibriSpeech clip with pink noise inserted at 0.6 to 2.6 s, through three models: the boxes of the tokens spoken in that window sit inside it](https://raw.githubusercontent.com/AlveeeRahman/WhatAreYouSaying/main/figures/controlled_noise_deg__2094-142345-0024.png)

## Install

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu whatareyousaying   # or /cu128 for an NVIDIA GPU
```

The package installs the `ways` module and the `ways` command. The degradation timeline (`--aadd` and
`ways quality`) also needs AADD, which is not on PyPI. WAYS prints the command that installs it when a
command needs it. Another PyPI project, `ways`, also installs a module called `ways`, so keep the two
in separate environments.

## Use

```bash
ways explain clip.wav --model openai/whisper-base --figure --out out/
ways explain clip.wav --transcript "the words you want scored" --prev-text "what was said before" --out out/
ways explain long.wav --start 120 --end 150 --prev-text-auto --out out/
ways explain clip.wav --light --out out/          # whisper-tiny on the CPU, for a laptop without a GPU
ways explain clip.wav --prev-text "what was said before" --word-sources --out out/   # per word: audio, earlier text, earlier words
python -m ways.testclip speech.flac test.wav      # a noisy test clip with a gap and a burst, made the same way every time
```

```python
import soundfile as sf
from ways import explain, load_backend
from ways.metrics import token_summary, clip_summary

wav, sr = sf.read("clip.wav", dtype="float32")          # 16 kHz mono
att = explain(load_backend("hf-whisper", "openai/whisper-base"), wav)
rows = token_summary(att)
print(clip_summary(att, rows))
```

## More

* [Repository and full README](https://github.com/AlveeeRahman/WhatAreYouSaying)
* [Documentation](https://buildforpeople.dev/docs/whatareyousaying/)
* [Light mode and a noisy test clip](https://github.com/AlveeeRahman/WhatAreYouSaying/blob/main/docs/light-mode.md)
* [Changelog](https://github.com/AlveeeRahman/WhatAreYouSaying/blob/main/CHANGELOG.md)
* [How to cite](https://github.com/AlveeeRahman/WhatAreYouSaying/blob/main/CITATION.cff)

MIT licence. Made by [Mr Pirate](https://buildforpeople.dev).
