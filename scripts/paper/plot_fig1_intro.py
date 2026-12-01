#!/usr/bin/env python3
"""Figure 1: update-only recall decay vs. continuous repair (recall only).

Each dataset panel and the shared legend are written as separate PDFs; the
layout (panel widths, spacing, legend placement) is set in
01_introduction.tex, so the panels can be tuned here independently.

Outputs (in --out-dir, default: this directory):
    fig1_intro_t2i10m.pdf, fig1_intro_laion10m.pdf, fig1_intro_legend.pdf
    (+ .png previews of the panels)

Usage:
    python3 figures/plot_fig1_intro.py
    python3 figures/plot_fig1_intro.py --out-dir figures

Data:
    "Updates only" is the no-repair update run. Its CSV used to live at
    Runtime-*/runtime_ngfix.csv, which was later overwritten with the NGFix
    periodic-repair run; the original no-repair data is kept as
    Runtime-*/runtime_updates_only.csv (git HEAD version of runtime_ngfix.csv).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "Results" / "Fig6-Dynamic"

# ---------------------------------------------------------------- knobs ----
DATASETS = (
    {
        "name": "t2i10m",
        "updates": RESULTS / "Runtime-T2I-10M" / "runtime_updates_only.csv",
        "repair": RESULTS / "Runtime-T2I-10M" / "runtime_relance.csv",
    },
    {
        "name": "laion10m",
        "updates": RESULTS / "Runtime-LAION-10M" / "runtime_updates_only.csv",
        "repair": RESULTS / "Runtime-LAION-10M" / "runtime_relance.csv",
    },
)

FIGSIZE = (6.4 * 0.5, 4.8 * 0.35)   # one panel, inches (width, height)
FONTSIZE = 11
# Frame position inside each panel canvas (fractions of the canvas).
SUBPLOT_ADJUST = dict(left=0.20, right=0.97, bottom=0.21, top=0.97)

# Same palette and markers as the evaluation time-series figures.
COLOR_UPDATES = "#8B4513"
COLOR_REPAIR = "#2ca02c"
MARKER_UPDATES = "^"
MARKER_REPAIR = "o"
LINEWIDTH = 1.5
MARKERSIZE = 3.0
BIN_MINUTES = 10          # one point per 10-minute window, as in Section 5

RECALL_YLIM = (0.80, 1.00)
RECALL_YTICKS = [0.80, 0.85, 0.90, 0.95, 1.00]
X_TICKS = [0, 1, 2, 3, 4, 5]

LEGEND_LABELS = ("No repair", "ReLACE")
LEGEND_SIZE = (FIGSIZE[0] * 2, 0.32)
# ---------------------------------------------------------------------------


def load_hours(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    out = frame[["avg_recall"]].astype(float).copy()
    out["minute"] = np.arange(len(out), dtype=float)
    out["group"] = (out["minute"] // BIN_MINUTES).astype(int)
    binned = out.groupby("group", as_index=False).agg(
        minute=("minute", "mean"),
        avg_recall=("avg_recall", "mean"),
    )
    binned["hour"] = binned["minute"] / 60.0
    return binned


def style_axes(ax) -> None:
    ax.set_xlim(0, 5)
    ax.set_ylim(*RECALL_YLIM)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Recall@10")
    ax.set_xticks(X_TICKS)
    ax.set_yticks(RECALL_YTICKS)
    ax.tick_params(axis="both", which="both", labelsize=FONTSIZE, pad=1)
    ax.xaxis.labelpad = 1
    ax.yaxis.labelpad = 1
    ax.grid(True, linestyle="--", alpha=0.7)


def legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], color=COLOR_UPDATES, marker=MARKER_UPDATES,
               linewidth=LINEWIDTH, markersize=MARKERSIZE, label=LEGEND_LABELS[0]),
        Line2D([0], [0], color=COLOR_REPAIR, marker=MARKER_REPAIR,
               linewidth=LINEWIDTH, markersize=MARKERSIZE, label=LEGEND_LABELS[1]),
    ]


def plot_legend(out_dir: Path) -> Path:
    fig = plt.figure(figsize=LEGEND_SIZE)
    fig.legend(
        handles=legend_handles(),
        loc="center",
        ncol=len(LEGEND_LABELS),
        frameon=False,
        fontsize=FONTSIZE,
        handlelength=1.6,
        columnspacing=1.2,
        handletextpad=0.4,
    )
    out_path = out_dir / "fig1_intro_legend.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(out_path)
    return out_path


def plot_one(spec: dict, out_dir: Path) -> Path:
    updates = load_hours(spec["updates"])
    repair = load_hours(spec["repair"])

    fig, ax = plt.subplots(figsize=FIGSIZE)
    line_kw = dict(linewidth=LINEWIDTH, markersize=MARKERSIZE, alpha=0.95, zorder=3)
    ax.plot(updates["hour"], updates["avg_recall"], color=COLOR_UPDATES,
            marker=MARKER_UPDATES, label=LEGEND_LABELS[0], **line_kw)
    ax.plot(repair["hour"], repair["avg_recall"], color=COLOR_REPAIR,
            marker=MARKER_REPAIR, label=LEGEND_LABELS[1], **line_kw)
    style_axes(ax)
    fig.subplots_adjust(**SUBPLOT_ADJUST)

    out_path = out_dir / f"fig1_intro_{spec['name']}.pdf"
    fig.savefig(out_path, format="pdf")
    fig.savefig(out_path.with_suffix(".png"), dpi=200)
    plt.close(fig)

    print(
        f"{spec['name']}: updates recall {updates['avg_recall'].iloc[0]:.3f}"
        f" -> {updates['avg_recall'].iloc[-1]:.3f}; "
        f"repair recall {repair['avg_recall'].iloc[0]:.3f}"
        f" -> {repair['avg_recall'].iloc[-1]:.3f}"
    )
    print(out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": FONTSIZE,
        "axes.labelsize": FONTSIZE,
        "xtick.labelsize": FONTSIZE,
        "ytick.labelsize": FONTSIZE,
        "legend.fontsize": FONTSIZE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    for spec in DATASETS:
        plot_one(spec, args.out_dir)
    plot_legend(args.out_dir)


if __name__ == "__main__":
    main()
