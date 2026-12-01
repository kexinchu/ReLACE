#!/usr/bin/env python3
"""Two separate Text2Image-10M repair figures.

t2i10m_repair_gain_per_second.pdf
    Recall@10 gain per second of online repair. Each repair set is 10k
    queries, run with 32 threads. The time is the wall-clock of that repair.
t2i10m_repair_gain_by_cohort.pdf
    The same Recall@10 gain split across test queries that failed, that were
    partly correct (partial), and perfect. Cohort numbers come
    from figures/gain_by_difficulty.csv.

Both figures use figsize (6.4 * 0.5, 4.8 * 0.5) inches.

Edit CURVES below, then redraw:

    python3 plot_gain_by_difficulty.py

Summary CSVs live in results/. Repair seconds are the "NGFix repair latency"
lines from logs/pipeline.log and logs/demand_shortfall.log.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
EF = 100
FIGSIZE = (6.4 * 0.5, 4.8 * 0.5)

# filename, label, color, marker, repair wall-clock seconds (None for the base)
CURVES = [
    ("base_after_insert_summary.csv", "No repair", "#1f77b4", "o", None),
    ("repair_hard_summary.csv", "Hardest queries", "#2ca02c", "^", 3.245),
    ("repair_easy_summary.csv", "Easiest queries", "#ff7f0e", "s", 0.799),
    ("repair_closest_summary.csv", "Nearest to workload", "#d62728", "D", 0.924),
    ("repair_hard_closest_summary.csv", "Nearest to hard workload (oracle)", "#9467bd", "v", 1.205),
]


def load_curve(filename):
    frame = pd.read_csv(os.path.join(RES, filename)).sort_values("efs")
    return frame


def recall_at(frame, efs):
    rows = frame.loc[frame["efs"] == efs, "recall"]
    if len(rows) != 1:
        raise RuntimeError(f"expected one row at efs={efs}")
    return float(rows.iloc[0])


def main():
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.titlesize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    loaded = []
    for filename, label, color, marker, repair_s in CURVES:
        frame = load_curve(filename)
        loaded.append((label, color, marker, repair_s, frame))
    base = loaded[0][4]
    base_recall = recall_at(base, EF)

    repairs = [item for item in loaded if item[3] is not None]
    gains = []
    per_second = []
    for label, _color, _marker, repair_s, frame in repairs:
        gain = recall_at(frame, EF) - base_recall
        gains.append(gain)
        per_second.append(gain / repair_s)
        print(f"{label}: gain {gain:+.6f} in {repair_s:.3f}s  per_second {gain / repair_s:.6f}", flush=True)

    os.makedirs(FIG, exist_ok=True)
    cost_pdf = os.path.join(FIG, "t2i10m_repair_gain_per_second.pdf")
    cohort_pdf = os.path.join(FIG, "t2i10m_repair_gain_by_cohort.pdf")

    fig_a, ax_a = plt.subplots(figsize=FIGSIZE)
    x = range(len(repairs))
    # Plot and label gain per second in units of 1e-3, so that the ratio of two
    # labels matches the ratio quoted in the text (e.g., 8.29 / 2.92 = 2.8x).
    per_second_milli = [value * 1e3 for value in per_second]
    ax_a.bar(
        list(x),
        per_second_milli,
        0.68,
        color=[item[1] for item in repairs],
        zorder=3,
    )
    for xi, height in zip(x, per_second_milli):
        ax_a.text(xi, height + 0.15, f"{height:.2f}", ha="center", va="bottom", fontsize=6.5)
    # The shared legend names the policies, so the bars carry no category labels.
    ax_a.set_xticks(list(x))
    ax_a.set_xticklabels([])
    ax_a.tick_params(axis="x", length=0)
    ax_a.set_ylabel(r"Gain per second ($\times 10^{-3}$)")
    ax_a.set_ylim(0, max(per_second_milli) * 1.28)
    ax_a.tick_params(axis="y", labelsize=9)
    ax_a.yaxis.label.set_size(9)
    ax_a.grid(True, axis="y", linewidth=0.4, alpha=0.45, zorder=0)
    ax_a.set_axisbelow(True)
    fig_a.subplots_adjust(left=0.25, right=0.98, bottom=0.22, top=0.96)
    fig_a.savefig(cost_pdf)
    plt.close(fig_a)

    cohort = pd.read_csv(os.path.join(FIG, "gain_by_difficulty.csv"))
    csv_name = {
        "Shortfall × demand": "Demand × shortfall",
        "Nearest to hard workload (oracle)": "Hard-Closest",
        "Nearest to workload": "Closest",
        "Easiest queries": "Easy",
        "Hardest queries": "Hard",
    }
    partial_buckets = {"0.1–0.3", "0.4–0.6", "0.7–0.9"}
    series = []
    fractions = None
    for _filename, label, color, _marker, repair_s in CURVES:
        if repair_s is None:
            continue
        rows = cohort.loc[cohort["policy"] == csv_name[label]]
        if len(rows) != 5:
            raise RuntimeError(f"gain_by_difficulty.csv is missing {label}")
        failed = float(rows.loc[rows["bucket"] == "0", "contribution"].iloc[0])
        perfect = float(rows.loc[rows["bucket"] == "1", "contribution"].iloc[0])
        partial = float(rows.loc[rows["bucket"].isin(partial_buckets), "contribution"].sum())
        if fractions is None:
            fractions = (
                float(rows.loc[rows["bucket"] == "0", "fraction"].iloc[0]),
                float(rows.loc[rows["bucket"].isin(partial_buckets), "fraction"].sum()),
                float(rows.loc[rows["bucket"] == "1", "fraction"].iloc[0]),
            )
        series.append((label, color, failed, partial, perfect))

    fig_b, ax_b = plt.subplots(figsize=FIGSIZE)
    group_x = list(range(3))
    width = 0.18
    center = (len(series) - 1) / 2.0
    for index, (label, color, failed, partial, perfect) in enumerate(series):
        offset = (index - center) * width
        ax_b.bar(
            [x + offset for x in group_x],
            [failed, partial, perfect],
            width,
            color=color,
            label=label,
            zorder=3,
        )
    ax_b.axhline(0, color="0.35", linewidth=0.6, zorder=2)
    ax_b.set_xticks(group_x)
    ax_b.set_xticklabels(
        [
            f"Failed\n{fractions[0] * 100:.1f}%",
            f"Partial\n{fractions[1] * 100:.1f}%",
            f"Perfect\n{fractions[2] * 100:.1f}%",
        ]
    )
    ax_b.set_ylabel("Change in recall@10")
    ax_b.tick_params(axis="x", labelsize=8.5)
    ax_b.tick_params(axis="y", labelsize=9)
    ax_b.yaxis.label.set_size(9)
    ax_b.grid(True, axis="y", linewidth=0.4, alpha=0.45, zorder=0)
    ax_b.set_axisbelow(True)
    # fig_b.legend(frameon=False, loc="upper right", fontsize=8, borderpad=0.1, handlelength=1.0)
    fig_b.subplots_adjust(left=0.25, right=0.98, bottom=0.22, top=0.96)
    fig_b.savefig(cohort_pdf)
    plt.close(fig_b)

    legend_pdf = os.path.join(FIG, "t2i10m_repair_legend.pdf")
    handles = [Patch(facecolor=color, edgecolor="none", label=label) for label, color, _failed, _partial, _perfect in series]
    fig_l = plt.figure(figsize=(6.4 * 0.5, 0.55))
    fig_l.legend(
        handles=handles,
        loc="center",
        ncol=2,
        frameon=False,
        fontsize=8,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.8,
        borderaxespad=0.0,
    )
    fig_l.savefig(legend_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig_l)
    print(f"wrote {cost_pdf}", flush=True)
    print(f"wrote {cohort_pdf}", flush=True)
    print(f"wrote {legend_pdf}", flush=True)


if __name__ == "__main__":
    main()
