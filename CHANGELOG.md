# Changelog

**Unreleased.** On branch waysV2, not yet in a release.

Three additions for long recordings, from issue #15, and the Are You Lying features inside the toolchain.

- **`ways ayl ...`.** The AYL commands run from `ways` as well as from `ayl`, with a clear message when the `ayl`
  extra is missing. The docs group the pages into What Are You Saying features and Are You Lying features.

- **Temperature fallback in long-form decoding.** `WhisperBackend.transcribe_long(wav,
  temperature_fallback=True, seed=0)` and `decode_windows` decode with Whisper's rule: temperatures
  0.0, 0.2, 0.4, 0.6, 0.8 and 1.0 in turn, a window decoded again at the next one while its compression
  ratio is above 2.4 or its average log-probability below -1.0, and skipped as silence when its
  no-speech probability is above 0.6 with a log-probability below -1.0. `decode_windows` reports every
  window: its start and end, the temperature it was kept at, the compression ratio, average
  log-probability and no-speech probability, every attempt, the prompt ids and the output ids. The
  decoding is transformers' long-form generate. The compression ratio is the one of OpenAI's whisper
  (zlib over the text), on which the 2.4 threshold is defined. A seed makes the sampling repeatable.
  `ways decode file.wav --fallback --seed 0 --trace-out trace.json` writes the report as a trace. The
  fallback is off by default, and `transcribe_long` without it is unchanged.
- **Exact window replay.** `ways explain file.wav --trace trace.json --window N` scores window N of a
  decoding trace under teacher forcing: the decoder input is the trace's prompt ids followed by its
  output ids, the audio is the window's span, and only the output's text tokens are scored. Timestamp
  tokens stay in the sequence and are listed in the output. The trace schema is `ways-trace/1`
  (`ways/trace.py`), and a single-window case format is read through an adapter. A window given only
  as text is tokenised, and the output says so. A trace that WAYS made itself is replayed on the
  features long-form decoding gave the encoder, cut from the whole file.
- **A whole-file scan.** `ways scan file.wav` (or `--trace trace.json`) runs word sources on every
  long-form window with its earlier text and writes `<file>_scan.csv` and `<file>_scan.json`: the
  words ranked by `d_prev_text - d_audio`. It is a reference-free ranking of words to check, not a
  hallucination detector. On a constructed recording where the earlier text plants an 8-word sentence
  over pink noise, the 8 planted words take the first 8 ranks with whisper-tiny and with whisper-base
  (`tests/test_long_form_models.py`).

## 1.0.0

Users asked for four things: to score a transcript they give, to pass in the text Whisper read before
a clip, to look at part of a long recording, and to run WAYS on a small laptop without a GPU.

- **Score a given transcript.** `ways explain --transcript "text"` or `--transcript-file` scores that
  text instead of the model's own. It is tokenized with the model's tokenizer behind the same start
  tokens the model generates and held fixed in every pass. Given back the model's own transcript, it
  gives the same tokens, timestamps and scores. In Python, `explain(..., transcript="text")`. The
  `openai-compat` backend cannot hold a transcript fixed and refuses with a message.
- **Earlier text.** `--prev-text` or `--prev-text-file` (Python `prev_text=`) gives Whisper the text
  that came before the clip, as the `<|startofprev|>` prompt its decoder reads in long recordings. It
  is used to transcribe the clip and in every scoring pass, and only the transcript's own tokens are
  scored. A long earlier text is shortened from the front, as Whisper shortens it. Moonshine and the
  `openai-compat` backend refuse it with a message.
- **A stretch of a long recording.** `--start` and `--end` (Python `start=`, `end=`) score a stretch
  of up to the model's window, and every time in the output is a time in the original file.
  `--prev-text-auto` transcribes the audio before the stretch on its own with Whisper's long-form
  decoding and uses it as the earlier text. The figure labels its time axis in the file's seconds.
- **Word sources.** `ways explain --word-sources` (Python `word_sources=True`) reports how much more
  surprising each word becomes when one thing is taken away: the audio (replaced by silence), the
  earlier text, or the words the transcript wrote before it in the same window. `--prev-text-map`
  (Python `prev_text_map=True`) adds the same for each earlier-text token. The mode is off by default
  and, apart from the word sources, adds only the run's settings to the summary. Moonshine reports no
  earlier-text value, and the `openai-compat` backend refuses the mode.
- **Light mode.** `--light` runs whisper-tiny on the CPU with 200 ms patches, 4 bands and 8 erased
  clips per batch. Flags you give win over the preset. With `--figure`, a light figure whose word labels
  crowd is drawn wider until they fit.
- **A noisy test clip.** `python -m ways.testclip` makes a test clip from a clean speech clip: a gap
  filled with room tone or silence, a burst of noise in it, and pink noise at a set SNR, all from a
  fixed seed, with a manifest of where each part lies and the SHA-256 of input and output.
  `docs/light-mode.md` walks through it on a LibriSpeech file.
- **Packaged for PyPI as `whatareyousaying`.** The import name and the command stay `ways`. AADD, which is not
  on PyPI, is no longer a dependency of the package. It is imported when a degradation timeline is
  asked for, and a missing AADD stops with the command that installs the pinned commit, which
  `requirements.txt` keeps. Library dependencies have version ranges, and `requirements.txt` and the
  lock files keep the exact versions. The PyPI page uses `docs/pypi.md`, whose links are absolute.
- **docs/help-wanted.md**: the open work for contributors (CI workflow, a live vLLM or llama.cpp run, a
  larger model, other languages, new tools, reproduction reports), linked from the README.

## 0.4.1

- Removed the quantum scorer tool and the patch-gate experiment (`q-select`, `ways/qgate.py`,
  `ways/qselect.py`, their fitted weights and experiments). PennyLane is no longer a dependency.

## 0.4.0

- **Faster scoring with the same scores.** The Whisper backend scores erased clips with PyTorch's fused
  attention kernel: 1.36x and 1.45x faster for whisper-tiny and whisper-base, every top patch and
  transcript unchanged on the 100 test-slice clips, largest change of any score 0.0002 nats
  (`experiments/check_fast_attention.py`). `fast_attention=False` restores the old path.

## 0.3.2

- **Two checks of the method.** `experiments/check_timestamps.py` joins pairs of utterances and
  confirms that a Whisper token timestamp is the token's start (23 of 23 pairs for whisper-base, 18 of
  20 for whisper-tiny, whose timestamps run about 0.2 s late). `experiments/check_spillover_frontend.py`
  holds Whisper's log-mel floor fixed and finds the spill-over changes by at most 0.002 at any layer.
- **CUDA clean-environment run.** `TORCH_INDEX=cu128 scripts/reproduce_clean_env.sh` installs the CUDA
  build in a fresh venv, runs all 50 tests on the GPU and writes `provenance/requirements-lock-cu128.txt`
  (103 pinned distributions).
- **`experiments/tool_examples.py`** regenerates the tool example figures, which had no script.
- Every figure was regenerated from its script. Boxes, counts and numbers are unchanged. Titles
  and row captions follow the current figure text.
- The per-run `provenance.json` files of earlier runs are removed. They no longer described those runs.
- `sound_token` takes one revision per model. README limitations shortened.

## 0.3.1

An independent review of the code and of the experiment scripts, and what it changed.

- **Fresh-clone re-runs work.** A model pass skips a clip only when its saved map exists
  (`experiments/common.py:resume_rows`). Before, the tracked row files made every pass skip all clips
  and the summaries then failed on the missing maps. `run_demand.sh` prepares the set when its cache is
  missing, `demand.py summarise` refuses to write empty results, and a run stopped by the time cap
  exits non-zero.
- **Clean install fixed.** The licence classifier that current setuptools rejects is removed, `scipy`
  is declared in `pyproject.toml`, `ruff` is pinned in `requirements.txt`, and the lock file carries the
  index line it needs. `docs/images/render.py` exits non-zero on a missing font or an overflow.
- **Paired noise-focus differences use the informative clips**, as the per-model ratios already did.
  The whisper-tiny differences change from -0.04 and -0.05 to -0.11 and -0.11, with intervals that
  exclude 0.
- **Black-box word-change map**: a punctuation-only word no longer shifts the alignment.
- **Guards**: Whisper clips over 30 s are refused, `ways latent` needs `--aadd` or `--window`, a band
  count that leaves an empty band is refused, a plug-in with a duplicate name no longer stops the CLI.
- `flag_profile` follows time for any patch length, and `PatchGrid.n_t` uses integer arithmetic. Both
  are unchanged at the default 100 ms.
- **Provenance**: `code_dirty` is recorded, an unpinned model resolves to the snapshot `main` points
  at, `ambiguous_case.py` pins its three models, and its result files hold repository-relative paths.
- Every figure is written through `ways.figure.save_figure` (no dates, fixed SVG ids).
- The sweep animation tries all 376 patches in the order the code erases them, band by band.
- Code comments removed. Field documentation moved into class docstrings. 7 new tests (50 in all).

## 0.3.0

- **cross-check**, a third registered tool: one model, one clip, one transcript, and for every token the
  erasure reading (first-ranked patch, band, share of erasure mass on the degraded audio) next to the
  encoder reading (gradient centre, width, share on the degraded audio at the top layer and the lowest
  share over layers), a verdict per token, the counts by each method and by both, one figure
  (`ways.figure.cross_check_figure`) and a Markdown table (`ways.tools.cross_check.table`). CLI
  `ways cross-check clip.wav --window a b` or `--aadd`.
- The ambiguous-clip experiment runs cross-check on the three models; README section comparing the
  five tokens of the noisy window under both readings.

## 0.2.2

- **The aud-cam counterpart of the controlled figure**: the same clip and the same three models
  (whisper-tiny added to `experiments/ambiguous_case.py`), one lane of per-token gradient saliency per
  model with the erasure test's first patch as a tick, under the controlled figure in the README.
- **experiments/ambiguous_wer.py**: the clean and the degraded transcript of each model on the
  ambiguous clip aligned to the gold, every word placed at its first-ranked erasure patch, the
  shared words joined; explains the WER change (and whisper-base's unchanged WER) through the noisy
  window. Figure and table in the README.

## 0.2.1

One ambiguous clip read in depth, and a per-token view in aud-cam.

- **aud-cam `tokens=True`** (`--tokens`): a gradient saliency per token and encoder layer, one
  backward pass per token from its own surprisal (`ways.latent.token_cam`), a per-token summary
  (`token_cam_summary`: centre, width, share on the degraded stretch, reading against the erasure
  test) and the token figure (`ways.figure.token_cam_figure`).
- The token map is gradient times activation per frame, Grad-CAM without the time pooling. Grad-CAM
  proper (`pooled=True`) is kept for comparison: on these encoders it places every token in the
  middle of the clip, so it is not used for the token view.
- **experiments/ambiguous_case.py**: the controlled noise example (LibriSpeech 2094-142345-0024)
  through whisper-base and moonshine-base, degraded and clean, with erasure, the per-frame map and
  pooled Grad-CAM placed against the spoken order; README section with the figure and the tables.
- Tests: the token summary and figure on synthetic arrays, the tool schema.

## 0.2.0

The two views become a tool framework, and the repository carries no project, machine or user
name anywhere.

- **Tool framework**: `ways.tools` is a package with a contract (`Tool`, `ToolResult`), a registry
  (`register`, `get`, `names`, `schemas`) and one module per tool. The CLI builds one subcommand per
  registered tool, so a plug-in that registers a `Tool` under the `ways.tools` entry-point group
  shows up in `ways tools` and runs as `ways <name>`. `call(name, audio=...)` runs a tool by name
  from a file path and returns a `ToolResult` with `to_json()`.
- **sound-token** and **aud-cam** as registered tools, with `--granular` on aud-cam writing the
  Grad-CAM lane, the spill-over lane and the per-layer summary as their own figures.
- **Figure system**: known damaged spans (one or a list) are drawn dashed and the words are counted
  against them instead of the detector; titles with explicit line breaks wrap per line; a text that
  runs off the page is a layout fault; tick labels outside the axis range are ignored by the check.
- **VoiceBank-DEMAND**: a third dataset with real recorded noise (CC BY 4.0), the noise switched on
  and off inside each sentence from the sample-aligned clean and noisy twins, 100 clips through
  three models under a 30-minute cap each, scored against the clean-recording word times.
- **Provenance**: every model pass of every experiment writes `provenance.json`; paths in public
  files are relative to the repository or `$WAYS_DATA/...`; the experiments read a plain data
  folder (`WAYS_DATA`) whose layout is documented in `experiments/common.py`.
- **Repository hygiene**: CHANGELOG, CONTRIBUTING, SECURITY, `.editorconfig`, a Makefile, ruff
  configuration, and `.gitignore` rules for assistant and editor context files.

## 0.1.0

First release: the STFT-patch erasure operator, three backends (Whisper, Moonshine, any
OpenAI-compatible server), the per-token scores and summaries, AADD degradation context, the
figure system, the latent view, the 100-clip VoxCeleb study, the controlled LibriSpeech set, the
detector-backbone check, the clean-environment execution test and the provenance manifests.
