#!/usr/bin/env python3
"""Plot the paper-facing Experiment 2 Pareto comparison from Table 5 sources.

Data are embedded from the NGFix fairness sweep that produced manuscript
Table 5 (artifact/results/ngfix_fairness/), not from the later revision
formal exp2 matrix.  Every plotted value is recorded below so the figure can
be regenerated from this file alone.

Outputs three independent dataset PDFs plus a separate 1x3 legend PDF.
Panel size is (6.4*0.6, 4.8*0.6) inches with 12 pt fonts.

Usage:
    python3 scripts/revision_experiments/plot_exp2_pareto_embedded.py
    python3 scripts/revision_experiments/plot_exp2_pareto_embedded.py --out-dir PATH
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D


@dataclass(frozen=True)
class Point:
    dataset: str
    method: str
    config: str
    recall_at_10: float
    p99_ms: float
    maintenance_cpu: float  # measured core-s/s


# Source: Table tab:ngfix-main-audit (ReLACE, NGFix-C, NGFix-L only).
# NGFix-A is a table row and is not drawn.
DATA = (
    Point("T2I-10M",   "ReLACE", "r_default",        0.9787, 18.21,  0.138),
    Point("T2I-10M",   "NGFix",  "i40_light_medium", 0.9191, 11.26,  0.686),
    Point("T2I-10M",   "NGFix",  "i40_light_small",  0.9167, 24.48,  0.422),

    Point("LAION-10M", "ReLACE", "r_default",        0.9471, 23.72,  0.152),
    Point("LAION-10M", "NGFix",  "i40_light_small",  0.9231, 21.59,  1.092),
    Point("LAION-10M", "NGFix",  "i5_heavy_medium",  0.9264, 16.92, 14.144),

    Point("WebVid-8M", "ReLACE", "r_default",        0.9704, 18.81,  0.192),
    Point("WebVid-8M", "NGFix",  "i40_light_small",  0.9449, 28.77,  0.525),
    Point("WebVid-8M", "NGFix",  "i5_heavy_medium",  0.9463, 28.72, 12.825),
)


DATASETS = ("T2I-10M", "LAION-10M", "WebVid-8M")
METHODS = ("ReLACE", "NGFix")
MARKERS = {"ReLACE": "o", "NGFix": "s"}
FRONTIER_COLORS = {"ReLACE": "#0072B2", "NGFix": "#D55E00"}
CMAP = "viridis"
FONTSIZE = 14
FIGSIZE = (6.4 * 0.6, 4.8 * 0.6)  # (3.84, 2.88)

# Manuscript Table 5 aliases.  C = closest-recall NGFix config in the table;
# L = lowest-cost NGFix config in the table.
TABLE5_POINTS = {
    "T2I-10M": {
        "ReLACE": "r_default",
        "NGFix-C": "i40_light_medium",
        "NGFix-L": "i40_light_small",
    },
    "LAION-10M": {
        "ReLACE": "r_default",
        "NGFix-C": "i5_heavy_medium",
        "NGFix-L": "i40_light_small",
    },
    "WebVid-8M": {
        "ReLACE": "r_default",
        "NGFix-C": "i5_heavy_medium",
        "NGFix-L": "i40_light_small",
    },
}


# Annotation offsets in points, relative to each star.
ANNOTATION_OFFSET = {
    "T2I-10M": {
        "ReLACE":  (10, -6, "left", "top"),
        "NGFix-L": (-8, 10, "right", "bottom"),
        "NGFix-C": (8, 8, "left", "bottom"),
    },
    "LAION-10M": {
        "ReLACE":  (10, 0, "left", "center"),
        "NGFix-L": (0, 12, "center", "bottom"),
        "NGFix-C": (0, 12, "center", "bottom"),
    },
    "WebVid-8M": {
        "ReLACE":  (10, -4, "left", "top"),
        "NGFix-L": (0, -14, "center", "top"),
        "NGFix-C": (0, 12, "center", "bottom"),
    },
}


def _slug(dataset: str) -> str:
    return dataset.replace("-", "").lower()


def annotate_highlights(ax, dataset: str, points: list[Point], norm: Normalize) -> None:
    aliases = {config: alias for alias, config in TABLE5_POINTS[dataset].items()}
    cmap = plt.get_cmap(CMAP)
    offsets = ANNOTATION_OFFSET[dataset]
    for point in points:
        alias = aliases.get(point.config)
        if alias is None:
            continue
        dx, dy, ha, va = offsets[alias]
        ax.scatter(
            point.maintenance_cpu,
            point.recall_at_10,
            s=160,
            marker="*",
            color=cmap(norm(point.p99_ms)),
            edgecolor="black",
            linewidth=0.7,
            zorder=5,
        )
        ax.annotate(
            alias,
            (point.maintenance_cpu, point.recall_at_10),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=11,
            fontweight="bold",
            zorder=6,
        )


def legend_handles() -> list[Line2D]:
    handles = [
        Line2D(
            [0], [0],
            color=FRONTIER_COLORS[method],
            marker=MARKERS[method],
            linestyle="-" if method == "NGFix" else "none",
            linewidth=1.8,
            markersize=7,
            markerfacecolor="0.85",
            markeredgecolor="0.25",
            label=method,
        )
        for method in METHODS
    ]
    handles.append(
        Line2D(
            [0], [0],
            color="none",
            marker="*",
            markersize=12,
            markerfacecolor="0.7",
            markeredgecolor="black",
            label="Table 4 point",
        )
    )
    return handles


def plot_dataset(dataset: str, output_dir: Path, norm: Normalize) -> Path:
    dataset_points = [p for p in DATA if p.dataset == dataset]
    fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)

    for method in METHODS:
        points = [p for p in dataset_points if p.method == method]
        ordered = sorted(points, key=lambda p: p.maintenance_cpu)

        ax.scatter(
            [p.maintenance_cpu for p in ordered],
            [p.recall_at_10 for p in ordered],
            c=[p.p99_ms for p in ordered],
            cmap=CMAP,
            norm=norm,
            marker=MARKERS[method],
            s=40 if method == "NGFix" else 50,
            edgecolor="0.25",
            linewidth=0.5,
            zorder=3,
        )
        if len(ordered) >= 2:
            ax.plot(
                [p.maintenance_cpu for p in ordered],
                [p.recall_at_10 for p in ordered],
                color=FRONTIER_COLORS[method],
                linewidth=1.6,
                zorder=2,
                alpha=0.95,
            )

    annotate_highlights(ax, dataset, dataset_points, norm)
    ax.set_xscale("log")
    # ax.set_title(dataset, fontsize=FONTSIZE, fontweight="bold")
    ax.set_xlabel("Maintenance CPU cost (core-s/s)", fontsize=FONTSIZE)
    ax.set_ylabel("Recall@10", fontsize=FONTSIZE)
    ax.tick_params(labelsize=FONTSIZE)
    ax.grid(alpha=0.22, which="both")
    xs = [p.maintenance_cpu for p in dataset_points]
    ys = [p.recall_at_10 for p in dataset_points]
    # Pad limits so callouts stay inside the axes and away from the colorbar.
    ax.set_xlim(min(xs) / 1.6, max(xs) * 2.4)
    y0, y1 = min(ys), max(ys)
    pad = max((y1 - y0) * 0.55, 0.014)
    ax.set_ylim(y0 - pad, y1 + pad)

    sm = ScalarMappable(norm=norm, cmap=plt.get_cmap(CMAP))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.92, pad=0.02)
    cbar.set_label("P99 latency (ms)", fontsize=FONTSIZE)
    cbar.ax.tick_params(labelsize=FONTSIZE)

    pdf = output_dir / f"exp2_embedded_pareto_{_slug(dataset)}.pdf"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return pdf


def plot_legend(output_dir: Path) -> Path:
    # Wide, short canvas so the three legend entries sit in one row.
    fig = plt.figure(figsize=(FIGSIZE[0] * 2.2, 0.55))
    fig.legend(
        handles=legend_handles(),
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=FONTSIZE,
        handlelength=2.2,
        columnspacing=1.6,
    )
    pdf = output_dir / "exp2_embedded_pareto_legend.pdf"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return pdf


def plot(output_dir: Path) -> list[Path]:
    plt.rcParams.update({
        "font.size": FONTSIZE,
        "axes.titlesize": FONTSIZE,
        "axes.labelsize": FONTSIZE,
        "xtick.labelsize": FONTSIZE,
        "ytick.labelsize": FONTSIZE,
        "legend.fontsize": FONTSIZE,
    })
    p99_values = [p.p99_ms for p in DATA]
    norm = Normalize(vmin=min(p99_values), vmax=max(p99_values))

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [plot_dataset(dataset, output_dir, norm) for dataset in DATASETS]
    outputs.append(plot_legend(output_dir))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("Results/Revision-Experiments/figures/formal"),
    )
    args = parser.parse_args()
    for path in plot(args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
