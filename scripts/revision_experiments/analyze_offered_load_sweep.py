#!/usr/bin/env python3
"""Validate and render the fixed-worker offered-load experiment."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

METHODS = ("Maintenance disabled", "Trace-only", "Full ReLACE")
LOADS = (600, 800, 1000, 1200, 1400, 1600, 1800, 2000)
STYLE = {
    "Maintenance disabled": dict(color="#4C78A8", marker="o"),
    "Trace-only": dict(color="#F58518", marker="s"),
    "Full ReLACE": dict(color="#54A24B", marker="^"),
}
SAFETY = ("deleted_vertices_returned", "invalid_adjacency_references", "premature_id_reuse",
          "degree_bound_violations", "deadlocks_stalls")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", help="legacy: write figures and tables to one directory")
    ap.add_argument("--figure-dir", help="directory for PDF/PNG figures")
    ap.add_argument("--table-dir", help="directory for CSV/LaTeX/validation outputs")
    ap.add_argument("--minutes", type=float, default=30)
    a = ap.parse_args()
    frame = pd.read_csv(a.input)
    required = {"method", "write_ratio_pct", "offered_ops_s", "foreground_workers", "achieved_ops_s",
                "offered_attainment_pct", "p99_latency_ms", "max_retired_object_backlog",
                "generated_ops", "completed_ops", *SAFETY}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    curve = frame[frame.write_ratio_pct == 10].copy()
    stress = frame[(frame.offered_ops_s == 1600) & frame.write_ratio_pct.isin((5, 10, 15))].copy()
    checks = {
        "row_count": len(frame) == 30,
        "all_fixed_32_workers": bool((frame.foreground_workers == 32).all()),
        "curve_full_factorial": len(curve) == 24 and set(curve.method) == set(METHODS)
            and set(curve.offered_ops_s) == set(LOADS)
            and not curve.duplicated(["method", "offered_ops_s"]).any(),
        "write_stress_full_factorial": len(stress) == 9 and set(stress.method) == set(METHODS)
            and set(stress.write_ratio_pct) == {5, 10, 15}
            and not stress.duplicated(["method", "write_ratio_pct"]).any(),
        "operation_accounting": bool((frame.completed_ops <= frame.generated_ops * 1.0001).all()),
        "attainment_bounded": bool((frame.achieved_ops_s <= frame.offered_ops_s * 1.02).all()),
        "correctness": bool((frame[list(SAFETY)] == 0).all().all()),
    }
    if not a.out_dir and not (a.figure_dir and a.table_dir):
        ap.error("provide --out-dir or both --figure-dir and --table-dir")
    figure_out = Path(a.figure_dir or a.out_dir)
    table_out = Path(a.table_dir or a.out_dir)
    figure_out.mkdir(parents=True, exist_ok=True)
    table_out.mkdir(parents=True, exist_ok=True)
    (table_out / "validation.json").write_text(
        json.dumps({"checks": checks, "ok": all(checks.values())}, indent=2) + "\n")

    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for method in METHODS:
        group = curve[curve.method == method].sort_values("offered_ops_s")
        ax.plot(group.offered_ops_s, group.achieved_ops_s, lw=1.8, ms=5.5,
                label=method, **STYLE[method])
    ax.plot(LOADS, LOADS, ls="--", lw=1, color="0.55", label="Ideal")
    ax.set_title("LAION-10M, 10% writes, 32 workers", fontsize=10)
    ax.set_xlabel("Offered operations/s"); ax.set_ylabel("Achieved operations/s")
    ax.set_xticks(LOADS); ax.tick_params(axis="x", rotation=30); ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(figure_out / "offered_vs_achieved_fixed32.pdf", bbox_inches="tight")
    fig.savefig(figure_out / "offered_vs_achieved_fixed32.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    table = stress[["write_ratio_pct", "method", "achieved_ops_s", "offered_attainment_pct",
                    "p99_latency_ms", "max_retired_object_backlog"]].copy()
    table["method"] = pd.Categorical(table["method"], categories=METHODS, ordered=True)
    table = table.sort_values(["write_ratio_pct", "method"])
    table.to_csv(table_out / "write_mix_stress.csv", index=False)
    tex = table.rename(columns={"write_ratio_pct": "Write mix (\\%)", "method": "Mode",
                                "achieved_ops_s": "Achieved ops/s", "offered_attainment_pct": "Completion (\\%)",
                                "p99_latency_ms": "P99 (ms)",
                                "max_retired_object_backlog": "Max retired backlog"})
    (table_out / "write_mix_stress.tex").write_text(tex.to_latex(index=False, float_format="%.3f") + "\n")
    print(json.dumps({"checks": checks, "ok": all(checks.values())}, indent=2))
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
