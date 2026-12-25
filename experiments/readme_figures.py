"""Two figures of the README's Install and use section.

`sources`: the word sources figure. One window of whisper-large-v3's long-form transcript of a
recording with a 20 s silence, the window where it wrote two sentences nobody said. Each word gets three
bars, the rise in its surprisal (nats) when the audio, the earlier text or the words before it in the
window are taken away. Reads experiments/results/hallucination/sources__whisper-large-v3.json (no
model run).

`light`: the light-mode figure. Makes the noisy test clip of docs/light-mode.md from a LibriSpeech
test-clean file (experiments/cache/librispeech, see docs/reproducibility.md) and runs
`ways explain test.wav --light --figure` on it, whisper-tiny on the CPU.

Usage: python experiments/readme_figures.py sources|light
Writes figures/word_sources__8230-279154_silence_20s__whisper-large-v3.png and
figures/light__1089-134686-0000.png (each with an svg twin), and for the light figure the test clip's
manifest, the run's JSON and its provenance record as experiments/results/light__1089-134686-0000__testclip.json,
__explain.json and provenance__light__1089-134686-0000.json. The light run loads whisper-tiny at the
revision pinned in experiments/common.py.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
SOURCES_JSON = HERE / "results/hallucination/sources__whisper-large-v3.json"
CLIP, WINDOW = "8230-279154_silence_20s", 2
SPEECH = HERE / "cache/librispeech/LibriSpeech/test-clean/1089/134686/1089-134686-0000.flac"
TESTCLIP = ["--snr", "20", "--gap", "12", "--fill", "room", "--burst", "0.4", "--seed", "8001"]
SOURCES = (("d_audio", "audio taken away (silence)"), ("d_prev_text", "earlier text taken away"),
           ("d_own_text", "earlier words in the window taken away"))


def window_words():
    """The words of the chosen window, as stored in the result file."""
    rec = next(r for r in json.loads(SOURCES_JSON.read_text())["recordings"] if r["clip"] == CLIP)
    return next(w for w in rec["windows"] if w["window"] == WINDOW)["words"]


def sources():
    import matplotlib.pyplot as plt
    import numpy as np

    from ways.figure import FigureStyle, _rc, save_figure, text_overlaps, wrap_to_width

    S = FigureStyle()
    words = window_words()
    n = len(words)
    invented = [i for i, w in enumerate(words) if w["cls"] == "invented"]
    vals = {k: np.array([np.nan if w[k] is None else w[k] for w in words], float) for k, _ in SOURCES}
    hi, lo = max(np.nanmax(v) for v in vals.values()), min(np.nanmin(v) for v in vals.values())
    _rc(S)
    fig_h = 5.6
    fig = plt.figure(figsize=(S.width_in, fig_h))
    left, right, top, bottom = 0.07, 0.99, 1 - 0.95 / fig_h, 1.15 / fig_h
    ax = fig.add_axes([left, bottom, right - left, top - bottom])
    axis_pt = (right - left) * S.width_in * 72
    x = np.arange(n)
    width = 0.27
    for j, ((key, label), col) in enumerate(zip(SOURCES, S.token_colours, strict=False)):
        ax.bar(x + (j - 1) * width, vals[key], width, color=col, label=label, zorder=3, linewidth=0)
    a, b = invented[0] - 0.5, invented[-1] + 0.5
    ax.axvspan(a, b, color=S.degraded, alpha=S.band_alpha * 0.6, lw=0, zorder=0)
    ax.axhline(0, color=S.muted, lw=0.8, zorder=2)
    ax.set_ylim(min(-1.0, lo - 0.5), hi * 1.18)
    ax.text((a + b) / 2, hi * 1.1, "two sentences nobody said", ha="center", va="center", fontsize=S.label_size, color=S.degraded)
    ax.text((-0.5 + a) / 2, hi * 1.1, "words of the recording", ha="center", va="center", fontsize=S.label_size, color=S.text_soft)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([w["word"] for w in words], rotation=90, ha="center", fontsize=S.label_size)
    ax.set_ylabel("rise in surprisal (nats)")
    ax.grid(axis="y", color=S.border, lw=0.6, zorder=1)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=S.label_size, handlelength=1.2,
              columnspacing=1.6, borderaxespad=0.2)
    title = ("whisper-large-v3, the second long-form window of a recording with a 20 s silence: how much more surprising each "
             "word becomes when one source is taken away")
    fig.text(left, 1 - 0.1 / fig_h, wrap_to_width(title, axis_pt, S.font_size, "bold", S.font), ha="left", va="top",
             fontsize=S.font_size, fontweight="bold", color=S.text)
    overlaps = text_overlaps(fig)
    if overlaps:
        raise RuntimeError(f"overlapping text: {overlaps}")
    out = FIG / f"word_sources__{CLIP}__whisper-large-v3.png"
    save_figure(fig, out, S.dpi, facecolor=S.background)
    plt.close(fig)
    print(out)


def light():
    import time

    from ways import provenance

    sys.path.insert(0, str(HERE))
    from common import REVISIONS

    if not SPEECH.exists():
        raise SystemExit(f"{SPEECH} is missing: download LibriSpeech test-clean as docs/reproducibility.md describes")
    dirty, t_start = provenance.git_dirty(), time.time()
    model = "openai/whisper-tiny"
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        subprocess.run([sys.executable, "-m", "ways.testclip", str(SPEECH), str(t / "test.wav"), *TESTCLIP], check=True)
        subprocess.run([sys.executable, "-m", "ways.cli", "explain", str(t / "test.wav"), "--light", "--revision", REVISIONS[model],
                        "--figure", "--out", str(t / "out")], check=True)
        name = f"light__{SPEECH.stem}"
        for suffix in (".png", ".svg"):
            shutil.copyfile(t / "out" / f"test{suffix}", FIG / f"{name}{suffix}")
        shutil.copyfile(t / "test.json", HERE / "results" / f"{name}__testclip.json")
        shutil.copyfile(t / "out" / "test.json", HERE / "results" / f"{name}__explain.json")
    m = provenance.manifest(inputs={"speech": str(SPEECH)}, seeds={"testclip": 8001}, models={model: REVISIONS[model]},
                            extra=dict(step="readme_figures.py light", device="cpu", testclip_args=TESTCLIP, wall_seconds=time.time() - t_start))
    m["code_dirty"] = dirty
    (HERE / "results" / f"provenance__{name}.json").write_text(json.dumps(m, indent=1, default=str))
    print(FIG / f"{name}.png")


if __name__ == "__main__":
    {"sources": sources, "light": light}[sys.argv[1]]()
