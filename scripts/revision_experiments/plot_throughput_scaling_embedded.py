#!/usr/bin/env python3
"""Paper-facing legacy supplement and worker-scaling plot.

Sources:
  * Results/Revision-Experiments/processed/exp3-formal.csv
  * Results/Revision-Experiments/processed/exp4-minimal-supplement-formal.csv

No data file is read at runtime.  The old two-point offered-load plot is kept
only as a preliminary artifact and is no longer regenerated here.  Generate
the fixed-32-worker formal curve with analyze_offered_load_sweep.py.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


# method, write %, offered ops/s, workers, achieved ops/s, P99 ms,
# completion %, max trace queue, max retired-object backlog
DATA = [
    # Existing Exp3 formal: maintenance-disabled and Full ReLACE offered sweep.
    ("Maintenance disabled", 5, 1000, 24, 999.970, 26.190, 99.9970, 0, 8978),
    ("Maintenance disabled", 5, 2000, 48, 1250.711, 62.134, 62.5355, 0, 17970),
    ("Full ReLACE", 5, 1000, 24, 999.973, 27.355, 99.9973, 0, 24),
    ("Full ReLACE", 5, 2000, 48, 1218.726, 64.142, 60.9363, 0, 49),
    ("Maintenance disabled", 10, 1000, 24, 1000.009, 25.430, 100.0009, 0, 18005),
    ("Maintenance disabled", 10, 2000, 48, 1198.997, 61.705, 59.9498, 0, 35981),
    ("Full ReLACE", 10, 1000, 24, 1000.009, 26.411, 100.0009, 0, 63),
    ("Full ReLACE", 10, 2000, 48, 1158.037, 63.723, 57.9018, 0, 51),
    ("Maintenance disabled", 15, 1000, 24, 1000.021, 25.778, 100.0021, 0, 27046),
    ("Maintenance disabled", 15, 2000, 48, 1146.568, 60.754, 57.3284, 0, 54011),
    ("Full ReLACE", 15, 1000, 24, 1000.021, 26.520, 100.0021, 0, 97),
    ("Full ReLACE", 15, 2000, 48, 1096.558, 63.162, 54.8279, 0, 100),
    # New formal trace-only offered sweep.
    ("Trace-only", 5, 1000, 24, 999.973, 25.491, 99.9973, 54, 8976),
    ("Trace-only", 5, 2000, 48, 1249.730, 62.482, 62.4865, 73, 17984),
    ("Trace-only", 10, 1000, 24, 1000.018, 25.743, 100.0018, 53, 18021),
    ("Trace-only", 10, 2000, 48, 1199.080, 61.803, 59.9540, 68, 35972),
    ("Trace-only", 15, 1000, 24, 1000.176, 25.875, 100.0176, 66, 27326),
    ("Trace-only", 15, 2000, 48, 1145.879, 61.004, 57.2939, 69, 54015),
    # New independent worker sweep: fixed 2,000 offered ops/s and 10% writes.
    ("Maintenance disabled", 10, 2000, 16, 862.242, 21.591, 43.1121, 0, 36018),
    ("Trace-only", 10, 2000, 16, 857.090, 21.747, 42.8545, 45, 36046),
    ("Full ReLACE", 10, 2000, 16, 817.864, 22.313, 40.8932, 33, 60),
    ("Maintenance disabled", 10, 2000, 32, 1208.101, 32.037, 60.4051, 0, 36025),
    ("Trace-only", 10, 2000, 32, 1208.618, 32.048, 60.4309, 95, 35990),
    ("Full ReLACE", 10, 2000, 32, 1171.326, 32.810, 58.5663, 58, 73),
]

OUT = Path(__file__).resolve().parents[2] / "Results/Revision-Experiments/figures"
METHODS = ("Maintenance disabled", "Trace-only", "Full ReLACE")
STYLE = {
    "Maintenance disabled": dict(color="#4C78A8", marker="o"),
    "Trace-only": dict(color="#F58518", marker="s"),
    "Full ReLACE": dict(color="#54A24B", marker="^"),
}


def rows(method=None, ratio=None, workers=None):
    result = DATA
    if method is not None:
        result = [x for x in result if x[0] == method]
    if ratio is not None:
        result = [x for x in result if x[1] == ratio]
    if workers is not None:
        result = [x for x in result if x[3] == workers]
    return result


def plot_offered():
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.15), sharex=True, sharey=True)
    for ax, ratio in zip(axes, (5, 10, 15)):
        for method in METHODS:
            # Only canonical 24/48-worker points belong to the offered-load sweep.
            points = sorted((x for x in rows(method, ratio) if x[3] == (24 if x[2] == 1000 else 48)), key=lambda x: x[2])
            ax.plot([x[2] for x in points], [x[4] for x in points], lw=1.8,
                    ms=5.5, label=method, **STYLE[method])
        ax.plot([1000, 2000], [1000, 2000], ls="--", lw=1, color="0.55", label="Ideal")
        ax.set_title(f"{ratio}% writes")
        ax.set_xlabel("Offered operations/s")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Achieved operations/s")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, .9))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"supplement_offered_vs_achieved.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_workers():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.15), sharex=True)
    for method in METHODS:
        # 48-worker values are the canonical Exp3 points; 16/32 are new runs.
        points = []
        for worker in (16, 32, 48):
            candidates = rows(method, 10, worker)
            if worker == 48:
                candidates = [x for x in candidates if x[2] == 2000]
            points.append(candidates[0])
        axes[0].plot([x[3] for x in points], [x[4] for x in points], lw=1.8, ms=5.5,
                     label=method, **STYLE[method])
        axes[1].plot([x[3] for x in points], [x[5] for x in points], lw=1.8, ms=5.5,
                     label=method, **STYLE[method])
    axes[0].set_ylabel("Achieved operations/s")
    axes[1].set_ylabel("Foreground P99 latency (ms)")
    for ax in axes:
        ax.set_xlabel("Foreground workers")
        ax.set_xticks((16, 32, 48))
        ax.grid(alpha=.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, .88))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"supplement_worker_scaling.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_representative_table():
    fields = ("method", "write_ratio_pct", "offered_ops_s", "workers", "achieved_ops_s",
              "p99_latency_ms", "completion_pct", "max_trace_queue", "max_retired_backlog")
    with (OUT / "supplement_representative_results.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(fields)
        for record in DATA:
            writer.writerow(record)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    plot_workers()
    write_representative_table()


if __name__ == "__main__":
    main()
