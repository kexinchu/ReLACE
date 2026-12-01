#!/usr/bin/env python3
"""Generate the two paper figures from measurements embedded in this file.

This script is deliberately self-contained: it reads no CSV or JSON files.
Update the constants below only when replacing formal measurements.
"""

from pathlib import Path

import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parents[2] / "Results/Revision-Experiments/figures"
METHODS = ("Baseline", "Trace-only", "ReLACE")
STYLE = {
    "Baseline": dict(color="#4C78A8", marker="o"),
    "Trace-only": dict(color="#F58518", marker="s"),
    "ReLACE": dict(color="#54A24B", marker="^"),
}

# Figure A: LAION-10M, 10% writes, 32 foreground workers.
# Each tuple is (offered operations/s, achieved operations/s).
OFFERED_DATA = {
    "Baseline": (
        (600, 599.982), (800, 799.972), (1000, 999.984), (1200, 1199.983),
        (1400, 1238.946), (1600, 1227.634), (1800, 1217.828), (2000, 1208.101),
    ),
    "Trace-only": (
        (600, 599.982), (800, 799.975), (1000, 999.984), (1200, 1199.983),
        (1400, 1238.109), (1600, 1227.815), (1800, 1218.088), (2000, 1208.618),
    ),
    "ReLACE": (
        (600, 599.982), (800, 799.971), (1000, 999.984), (1200, 1199.982),
        (1400, 1206.176), (1600, 1193.692), (1800, 1182.612), (2000, 1171.326),
    ),
}

# Figure B: LAION-10M, 2,000 offered ops/s, 10% writes.
# Each tuple is (foreground workers, achieved operations/s, P99 latency ms).
WORKER_DATA = {
    "Baseline": ((16, 862.242, 21.591), (32, 1208.101, 32.037), (48, 1198.997, 61.705)),
    "Trace-only": ((16, 857.090, 21.747), (32, 1208.618, 32.048), (48, 1199.080, 61.803)),
    "ReLACE": ((16, 817.864, 22.313), (32, 1171.326, 32.810), (48, 1158.037, 63.723)),
}


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_offered_load():
    fig, ax = plt.subplots(figsize=(6.4 * 0.8, 4.8 * 0.5))
    for method in METHODS:
        points = OFFERED_DATA[method]
        ax.plot(
            [p[0] for p in points],
            [p[1] for p in points],
            lw=1.8,
            ms=5.5,
            label=method,
            **STYLE[method],
        )
    loads = tuple(p[0] for p in OFFERED_DATA[METHODS[0]])
    ax.plot(loads, loads, ls="--", lw=1, color="0.55", label="Ideal")
    # ax.set_title("LAION-10M, 10% writes, 32 workers", fontsize=12)
    ax.set_xlabel("Offered ops/s", fontsize=13)
    ax.set_ylabel("Achieved ops/s", fontsize=13)
    ax.set_xticks(loads)
    ax.tick_params(axis="x", labelsize=13)
    ax.tick_params(axis="y", labelsize=13)
    ax.grid(alpha=0.25)
    # Axes-fraction anchor: change (x, y) to move the legend.
    ax.legend(
        frameon=False,
        fontsize=13,
        loc="upper left",
        bbox_to_anchor=(-0.01, 1.05),
    )

    # Inset: Baseline and Trace-only nearly coincide on the main
    # axes; zoom offered∈[1600,2000] / achieved∈[1205,1240] to separate them.
    axins = ax.inset_axes([0.52, 0.12, 0.35, 0.28])
    for method in METHODS:
        points = OFFERED_DATA[method]
        axins.plot(
            [p[0] for p in points],
            [p[1] for p in points],
            lw=1.5,
            ms=4.5,
            **STYLE[method],
        )
    axins.set_xlim(1550, 1650)
    axins.set_ylim(1226, 1229)
    axins.set_xticks((1600,))
    axins.tick_params(labelsize=9)
    axins.grid(alpha=0.25)
    ax.indicate_inset_zoom(axins, edgecolor="0.35", linewidth=0.8)

    fig.tight_layout()
    save(fig, "paper_figA_offered_vs_achieved")


def plot_worker_panel(y_index: int, ylabel: str, stem: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4 * 0.4, 4.8 * 0.45))
    for method in METHODS:
        points = WORKER_DATA[method]
        workers = [p[0] for p in points]
        ax.plot(
            workers,
            [p[y_index] for p in points],
            lw=1.8,
            ms=5.5,
            label=method,
            **STYLE[method],
        )
    ax.set_xlabel("Foreground workers", fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_xticks((16, 32, 48))
    ax.tick_params(labelsize=13)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save(fig, stem)


def plot_worker_legend() -> None:
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0], [0],
            color=STYLE[method]["color"],
            marker=STYLE[method]["marker"],
            linestyle="-",
            linewidth=1.8,
            markersize=7,
            label=method,
        )
        for method in METHODS
    ]
    fig = plt.figure(figsize=(6.4 * 0.5 * 2.2, 0.55))
    fig.legend(
        handles=handles,
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=13,
        handlelength=2.2,
        columnspacing=1.6,
    )
    save(fig, "paper_figB_worker_scaling_legend")


def plot_worker_scaling():
    plot_worker_panel(1, "Achieved ops/s", "paper_figB_achieved_ops")
    plot_worker_panel(2, "P99 latency (ms)", "paper_figB_p99_latency")
    plot_worker_legend()


def main():
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    plot_offered_load()
    plot_worker_scaling()


if __name__ == "__main__":
    main()
