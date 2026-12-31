"""The paper's figures, drawn from the committed tables and score files with the WAYS figure style.

rq1_auroc__<split>     the AUROC of every score with its 95 % interval, per model and class
rq1_shapley__<split>   the Shapley value of each source and the audio and earlier-words interaction, by class,
                       for each model (median and interquartile range)
rq1_operators__<split> the AUROC of the source scores under each way of taking a source away

Usage: python -m paper.study.figures   (every split whose tables exist)
Writes paper/figures/<name>.png with an svg twin.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from paper.study import game, tables  # noqa: E402
from paper.study.common import PAPER, RESULTS, WHISPERS  # noqa: E402

FIG = PAPER / "figures"
CLASSES = tables.CLASSES
ORDER = ["surprisal", "entropy", "neg_avg_logprob", "no_speech_prob", "compression_ratio", "neg_d_A", "neg_phi_A", "neg_I_AC"]
LABEL = {"surprisal": "surprisal", "entropy": "entropy", "neg_avg_logprob": "−avg log-prob", "no_speech_prob": "no-speech prob",
         "compression_ratio": "compression ratio", "neg_d_A": "−d_A (primary)", "neg_phi_A": "−φ_A", "neg_I_AC": "−I_AC"}


class _S:
    """The WAYS figure style (ways/figure.py, FigureStyle and _rc), copied so the figures draw without importing the
    ways package, which needs torch."""
    width_in, font, font_size, label_size = 12.0, "DejaVu Sans", 12.0, 10.0
    background, text, text_soft, muted, border = "#fcfcfb", "#0b0b0b", "#52514e", "#77766f", "#e4e3df"
    token_colours = ("#2a78d6", "#c2185b", "#1b9e77", "#7e3fc2")


def _style():
    S = _S()
    plt.rcParams.update({"font.family": S.font, "font.size": S.font_size, "axes.titlesize": S.font_size, "axes.labelsize": S.font_size,
                         "xtick.labelsize": S.label_size, "ytick.labelsize": S.label_size, "figure.facecolor": S.background,
                         "axes.facecolor": S.background, "axes.edgecolor": S.border, "xtick.color": S.text_soft, "ytick.color": S.text_soft,
                         "axes.labelcolor": S.text_soft, "svg.fonttype": "none", "svg.hashsalt": "ways", "path.simplify": False})
    return S


def _save(fig, name):
    """PNG and an SVG twin without the metadata that changes between runs, as ways.figure.save_figure writes them."""
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, metadata={"Software": None})
    fig.savefig(FIG / f"{name}.svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)


def auroc_figure(split):
    t = json.loads((RESULTS / "rq1" / split / "tables.json").read_text())["models"]
    S = _style()
    models = [m.split("/")[-1] for m in WHISPERS if m.split("/")[-1] in t]
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(S.width_in, 0.42 * len(ORDER) * len(models) / 2 + 1.6), sharey=True)
    for ax, cls in zip(axes, CLASSES, strict=True):
        y = 0
        ticks, labels = [], []
        for m in models:
            e = t[m]["classes"].get(cls, {}).get("scores", {})
            for k in ORDER:
                if k not in e:
                    continue
                a, (lo, hi) = e[k]["auroc"], e[k]["auroc_ci"]
                col = S.token_colours[0] if k == "neg_d_A" else (S.token_colours[2] if k.startswith("neg_") and k != "neg_avg_logprob" else S.muted)
                ax.plot([lo, hi], [y, y], color=col, lw=1.4)
                ax.plot([a], [y], "o", color=col, ms=4)
                ticks.append(y)
                labels.append(f"{m}  {LABEL[k]}")
                y -= 1
            y -= 0.8
        ax.axvline(0.5, color=S.border, lw=0.8)
        ax.set_xlim(0.0, 1.0)
        ax.set_title(f"{cls} against spoken", fontsize=S.label_size, color=S.text_soft, loc="left")
        ax.set_xlabel("AUROC, 95 % interval over recordings", fontsize=S.label_size)
        if cls == CLASSES[0]:
            first_ticks, first_labels = ticks, labels
    axes[0].set_yticks(first_ticks)
    axes[0].set_yticklabels(first_labels, fontsize=S.label_size - 2)
    fig.suptitle(f"RQ1, {split} split: how well each score separates the class from spoken words", x=0.01, ha="left", fontsize=S.font_size)
    fig.tight_layout()
    _save(fig, f"rq1_auroc__{split}")


def shapley_figure(split):
    S = _style()
    models = [m for m in WHISPERS if (RESULTS / "rq1" / split / f"scores__{m.split('/')[-1]}.csv.gz").exists()]
    keys = [("phi_A_primary", "φ audio"), ("phi_B_primary", "φ earlier text"), ("phi_C_primary", "φ earlier words"), ("I_AC_primary", "I audio×words")]
    fig, axes = plt.subplots(1, len(models), figsize=(S.width_in, 3.4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models, strict=True):
        d = tables.load(split, m)
        for ci, cls in enumerate(("spoken",) + CLASSES):
            sub = d[d.cls == cls]
            for ki, (k, _) in enumerate(keys):
                v = sub[k].to_numpy()
                if not len(v):
                    continue
                x = ci + (ki - 1.5) * 0.19
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                ax.plot([x, x], [q1, q3], color=S.token_colours[ki], lw=3, solid_capstyle="butt")
                ax.plot([x], [med], "o", color="white", ms=3, mec=S.token_colours[ki])
        ax.axhline(0, color=S.border, lw=0.8)
        ax.set_xticks(range(len(CLASSES) + 1))
        ax.set_xticklabels(("spoken",) + CLASSES, fontsize=S.label_size - 1)
        ax.set_title(m.split("/")[-1], fontsize=S.label_size, color=S.text_soft, loc="left")
    axes[0][0].set_ylabel("nats (median, interquartile range)", fontsize=S.label_size)
    for ki, (_, lab) in enumerate(keys):
        axes[0][-1].plot([], [], color=S.token_colours[ki], lw=3, label=lab)
    fig.legend(*axes[0][-1].get_legend_handles_labels(), fontsize=S.label_size - 1, frameon=False, loc="lower center", ncol=len(keys))
    fig.suptitle(f"Shapley values of the three sources and the audio and earlier-words interaction, {split} split", x=0.01, ha="left",
                 fontsize=S.font_size)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, f"rq1_shapley__{split}")


def operators_figure(split):
    t = json.loads((RESULTS / "rq1" / split / "tables.json").read_text())["models"]
    S = _style()
    variants = list(game.VARIANTS)
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(S.width_in, 3.2), sharey=True)
    for ax, cls in zip(axes, CLASSES, strict=True):
        for mi, (m, r) in enumerate(t.items()):
            sens = r["sensitivity"].get(cls)
            if not sens:
                continue
            ax.plot(range(len(variants)), [sens[v]["neg_d_A"] for v in variants], "o-", color=S.token_colours[mi % 4], lw=1.2, ms=4, label=m)
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels(variants, fontsize=S.label_size - 1)
        ax.set_ylim(0.5, 1.0)
        ax.set_title(f"{cls}: −d_A by operator", fontsize=S.label_size, color=S.text_soft, loc="left")
    axes[0].set_ylabel("AUROC", fontsize=S.label_size)
    axes[-1].legend(fontsize=S.label_size - 2, frameon=False, loc="lower right")
    fig.suptitle(f"Does the result depend on how a source is taken away? {split} split", x=0.01, ha="left", fontsize=S.font_size)
    fig.tight_layout()
    _save(fig, f"rq1_operators__{split}")


def main():
    for split in ("dev", "test"):
        if (RESULTS / "rq1" / split / "tables.json").exists():
            auroc_figure(split)
            shapley_figure(split)
            operators_figure(split)
    print("figures written to", FIG.relative_to(PAPER.parent))


if __name__ == "__main__":
    main()
