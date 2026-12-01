#!/usr/bin/env python3
"""Recall@10 versus latency for the five Text2Image-10M repair curves."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = str(Path(__file__).resolve().parents[2] / 'experiments/t2i10m_query_sets')
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

CURVES = [
    ("base_after_insert_summary.csv", "Base Index", "#1f77b4", "o"),
    ("repair_easy_summary.csv", "With Easy Query", "#ff7f0e", "s"),
    ("repair_hard_summary.csv", "With Hard Query", "#2ca02c", "^"),
    ("repair_closest_summary.csv", "Closest to Test", "#d62728", "D"),
    ("repair_hard_closest_summary.csv", "Closest to Hard Test", "#9467bd", "v"),
]


def main():
    os.makedirs(FIG, exist_ok=True)
    frames = []
    for filename, label, color, marker in CURVES:
        df = pd.read_csv(os.path.join(RES, filename)).sort_values("efs")
        frames.append((label, color, marker, df))
    base = frames[0][3].set_index("efs")["recall"]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    plotted = []
    for label, color, marker, df in frames:
        axes[0].plot(df["latency_ms"], df["recall"], color=color, marker=marker,
                     markersize=4.5, linewidth=1.4, label=label)
        gain = df["recall"].to_numpy() - base.loc[df["efs"]].to_numpy()
        axes[1].plot(df["latency_ms"], gain, color=color, marker=marker,
                     markersize=4.5, linewidth=1.4, label=label)
        plotted.append(df.assign(curve=label, recall_gain=gain))
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_ylabel("Recall@10")
    axes[0].grid(True, linewidth=0.4, alpha=0.45)
    axes[0].legend(frameon=True, fontsize=7, loc="lower right")
    axes[1].axhline(0, color="0.5", linewidth=0.8)
    axes[1].set_xlabel("Latency (ms)")
    axes[1].set_ylabel("Recall@10 gain over base")
    axes[1].grid(True, linewidth=0.4, alpha=0.45)
    fig.tight_layout()
    pdf = os.path.join(FIG, "t2i10m_query_repair_recall_latency.pdf")
    png = os.path.join(FIG, "t2i10m_query_repair_recall_latency.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=160)
    pd.concat(plotted, ignore_index=True).to_csv(os.path.join(FIG, "plotted_points.csv"), index=False)
    print(f"wrote {pdf}", flush=True)


if __name__ == "__main__":
    main()
