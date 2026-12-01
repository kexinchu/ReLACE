#!/usr/bin/env python3
"""Generate the revision figures from normalized experiment CSV files."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {"ReLACE": "#0072B2", "NGFix": "#D55E00", "Baseline": "#777777"}


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def overhead(frame, out):
    required = {"config_id", "avg_latency_ms", "p95_latency_ms", "p99_latency_ms"}
    if not required <= set(frame):
        return
    x = np.arange(len(frame)); width = 0.25
    labels = frame["config_id"].str.replace(r"_s\d+$", "", regex=True)
    fig, ax = plt.subplots(figsize=(max(6, len(frame) * 1.25), 3.8))
    for offset, col, label in [(-width, "avg_latency_ms", "Mean"), (0, "p95_latency_ms", "P95"), (width, "p99_latency_ms", "P99")]:
        ax.bar(x + offset, frame[col], width, label=label)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("Foreground latency (ms)"); ax.legend(frameon=False)
    save(fig, out, "exp1_foreground_latency")

    resource_cols = [c for c in ["mean_cpu_cores", "additional_memory_gb"] if c in frame]
    if resource_cols:
        fig, axes = plt.subplots(1, len(resource_cols), figsize=(5 * len(resource_cols), 3.8), squeeze=False)
        for ax, col in zip(axes[0], resource_cols):
            ax.bar(x, frame[col], color="#56B4E9")
            ax.set_xticks(x, labels, rotation=20, ha="right")
            ax.set_ylabel("CPU cores" if col == "mean_cpu_cores" else "Additional memory (GB)")
        save(fig, out, "exp1_resource_overhead")


def pareto(group, x, y):
    ordered = group.sort_values([x, y], ascending=[True, False])
    keep, best = [], -np.inf
    for idx, row in ordered.iterrows():
        if row[y] > best:
            keep.append(idx); best = row[y]
    return ordered.loc[keep]


def frontiers(frame, out):
    needed = {"dataset", "method", "config_id", "mean_recall_at_10", "p99_latency_ms", "maintenance_budget_core_s_per_s"}
    if not needed <= set(frame):
        return
    datasets = list(dict.fromkeys(frame["dataset"]))
    for x, name, xlabel in [
        ("maintenance_budget_core_s_per_s", "exp2_budget_recall_frontier", "Maintenance budget (core-s/s)"),
        ("p99_latency_ms", "exp2_latency_recall_frontier", "Foreground P99 latency (ms)"),
    ]:
        fig, axes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 4.2), squeeze=False, sharey=True)
        for ax, dataset in zip(axes[0], datasets):
            ds = frame[frame.dataset == dataset]
            for method, group in ds.groupby("method", sort=False):
                ax.scatter(group[x], group.mean_recall_at_10, label=method, color=COLORS.get(method))
                pf = pareto(group, x, "mean_recall_at_10")
                ax.plot(pf[x], pf.mean_recall_at_10, color=COLORS.get(method), marker="o")
            ax.set_title(dataset); ax.set_xlabel(xlabel); ax.grid(alpha=.2)
            ax.margins(x=.06, y=.12)
        axes[0][0].set_ylabel("Exact recall@10"); axes[0][-1].legend(frameon=False)
        save(fig, out, name)


def stress(frame, out):
    needed = {"write_ratio_pct", "method", "offered_ops_s", "p99_latency_ms", "achieved_ops_s"}
    if not needed <= set(frame):
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for (method, offered), group in frame.groupby(["method", "offered_ops_s"], sort=False):
        group = group.sort_values("write_ratio_pct")
        label = f"{method}, {offered:g} ops/s"
        axes[0].plot(group.write_ratio_pct, group.p99_latency_ms, marker="o", label=label)
        axes[1].plot(group.write_ratio_pct, group.achieved_ops_s, marker="o", label=label)
    axes[0].set_ylabel("Foreground P99 latency (ms)")
    axes[1].set_ylabel("Achieved operations/s")
    for ax in axes: ax.set_xlabel("Write ratio (%)"); ax.grid(alpha=.2)
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, out, "exp3_performance")

    pressure={"lock_wait_p99_us":"Lock-wait P99 (us)","max_retired_object_backlog":"Maximum retired-object backlog"}
    if set(pressure) <= set(frame) and frame[list(pressure)].notna().all().all():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for (method, offered), group in frame.groupby(["method", "offered_ops_s"], sort=False):
            group=group.sort_values("write_ratio_pct"); label=f"{method}, {offered:g} ops/s"
            for ax,col in zip(axes,pressure): ax.plot(group.write_ratio_pct,group[col],marker="o",label=label)
        for ax,(col,label) in zip(axes,pressure.items()): ax.set_xlabel("Write ratio (%)"); ax.set_ylabel(label); ax.grid(alpha=.2)
        axes[1].legend(frameon=False,fontsize=8); save(fig,out,"exp3_synchronization_reclamation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1"); ap.add_argument("--exp2"); ap.add_argument("--exp3")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(); out = Path(args.out_dir)
    if args.exp1: overhead(pd.read_csv(args.exp1), out)
    if args.exp2: frontiers(pd.read_csv(args.exp2), out)
    if args.exp3: stress(pd.read_csv(args.exp3), out)


if __name__ == "__main__":
    main()
