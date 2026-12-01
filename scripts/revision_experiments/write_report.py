#!/usr/bin/env python3
"""Write an evidence-backed narrative summary after all formal runs finish."""

import argparse
from pathlib import Path

import pandas as pd


ORDER = ["off", "trace", "score", "repair", "full"]
ERRORS = ["deleted_vertices_returned", "invalid_adjacency_references",
          "premature_id_reuse", "degree_bound_violations", "deadlocks_stalls"]


def notes(value):
    return dict(item.split("=", 1) for item in str(value).split(";") if "=" in item)


def truthy(value):
    return value is True or str(value).strip().lower() == "true"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1", required=True)
    ap.add_argument("--exp2-selected", required=True)
    ap.add_argument("--exp3", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    exp1 = pd.read_csv(args.exp1)
    exp1["mode"] = exp1.config_id.str.replace(r"_s\d+$", "", regex=True)
    exp1["order"] = exp1["mode"].map({x: i for i, x in enumerate(ORDER)})
    exp1 = exp1.sort_values("order").reset_index(drop=True)
    exp1["delta_p99"] = exp1.p99_latency_ms.diff().fillna(0)
    exp1["delta_cpu"] = exp1.mean_cpu_cores.diff().fillna(0)
    exp1["delta_memory"] = exp1.additional_memory_gb.diff().fillna(0)
    incremental_steps = exp1.iloc[1:]
    expensive_tail = incremental_steps.loc[incremental_steps.delta_p99.idxmax()]
    expensive_cpu = incremental_steps.loc[incremental_steps.delta_cpu.idxmax()]
    expensive_memory = incremental_steps.loc[incremental_steps.delta_memory.idxmax()]
    full = exp1[exp1["mode"] == "full"].iloc[0]
    full_notes = notes(full.notes)
    completed_ops = int(full_notes["completed_ops"])
    generated_ops = int(full_notes["generated_ops"])
    achieved_ops_s = completed_ops / (float(full.run_hours) * 3600.0)
    total_attainment = completed_ops / generated_ops * 100.0
    pace_verdict = "kept pace with" if total_attainment >= 99.0 else "did not keep pace with"

    selected = pd.read_csv(args.exp2_selected)
    exp3 = pd.read_csv(args.exp3)
    safety = {name: int(exp3[name].sum()) for name in ERRORS}

    lines = [
        "# Formal revision experiment summary", "",
        "## Experiment 1 — foreground and maintenance overhead", "",
        f"The largest incremental P99 change was the `{expensive_tail['mode']}` step "
        f"({expensive_tail['delta_p99']:+.3f} ms versus the preceding mode).",
        f"The largest incremental CPU change was the `{expensive_cpu['mode']}` step "
        f"({expensive_cpu['delta_cpu']:+.3f} cores).",
        f"The largest incremental memory change was the `{expensive_memory['mode']}` step "
        f"({expensive_memory['delta_memory']:+.3f} GB).",
        f"Full ReLACE achieved {achieved_ops_s:.2f} total operations/s "
        f"({float(full.goodput_qps):.2f} search queries/s) at P99={float(full.p99_latency_ms):.3f} ms "
        f"under the 1,000 ops/s, 95:5 workload and {pace_verdict} the offered rate "
        f"({completed_ops:,}/{generated_ops:,}, {total_attainment:.2f}% completed; 99% criterion).", "",
        "## Experiment 2 — resource–quality frontier", "",
        "NGFix rows report full-run aggregates spanning the pre-rebuild, active-repair, "
        "and post-rebuild phases. They should therefore be interpreted as temporal "
        "averages: short repair-window tail-latency spikes can be higher than the table's "
        "aggregate P99, and post-rebuild recall can differ from the pre-rebuild level.", "",
        "The table below reproduces the selected measured operating points. `matched=False` "
        "means the finite sweep did not contain a pair within the predeclared 5% tolerance.", "",
        "| Dataset | Point | Method | Recall@10 | P95 ms | P99 ms | Budget core-s/s | Matched |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for _, row in selected.iterrows():
        lines.append(
            f"| {row.dataset} | {row.operating_point} | {row.method} | "
            f"{float(row.mean_recall_at_10):.4f} | {float(row.p95_latency_ms):.3f} | "
            f"{float(row.p99_latency_ms):.3f} | "
            f"{float(row.maintenance_budget_core_s_per_s):.4f} | {truthy(row.matched)} |"
        )

    lines += ["", "Matched comparison conclusions:", ""]
    for dataset, group in selected.groupby("dataset", sort=False):
        conclusions = []
        for point, label in (("equal_maintenance_budget", "equal budget"),
                             ("equal_p99_bound", "equal P99")):
            pair = group[group.operating_point == point]
            if len(pair) != 2 or not all(truthy(value) for value in pair.matched):
                conclusions.append(f"{label}: no pair within the predeclared 5% tolerance")
                continue
            recalls = pair.set_index("method").mean_recall_at_10.astype(float)
            delta = recalls["ReLACE"] - recalls["NGFix"]
            winner = "ReLACE" if delta > 0 else "NGFix" if delta < 0 else "neither method"
            conclusions.append(f"{label}: {winner} has the higher recall (ReLACE−NGFix={delta:+.4f})")
        lines.append(f"- **{dataset}:** " + "; ".join(conclusions) + ".")

    lines += ["", "## Experiment 3 — concurrency and reclamation stress", "",
              "| Method | Offered ops/s | Worst P99 ms | Minimum attainment | Max lock P99 us | Max retired backlog |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for (method, offered), group in exp3.groupby(["method", "offered_ops_s"], sort=False):
        lines.append(
            f"| {method} | {offered:g} | {group.p99_latency_ms.max():.3f} | "
            f"{group.offered_attainment_pct.min():.2f}% | {group.lock_wait_p99_us.max():.3f} | "
            f"{int(group.max_retired_object_backlog.max())} |"
        )
    lines += ["", "Safety-counter totals:", ""]
    for name, value in safety.items():
        lines.append(f"- `{name}`: {value}")
    safety_verdict = "No tested safety violation was observed." if all(value == 0 for value in safety.values()) \
        else "At least one safety counter was nonzero; the tested implementation is not validated as safe."
    worst_tail = exp3.loc[exp3.p99_latency_ms.astype(float).idxmax()]
    worst_attainment = exp3.loc[exp3.offered_attainment_pct.astype(float).idxmin()]
    baseline = exp3[exp3.method == "Baseline"].set_index(["offered_ops_s", "write_ratio_pct"])
    relative = []
    for row in exp3[exp3.method != "Baseline"].itertuples():
        base = baseline.loc[(row.offered_ops_s, row.write_ratio_pct)]
        relative.append({
            "method": row.method,
            "offered": float(row.offered_ops_s),
            "ratio": float(row.write_ratio_pct),
            "p99_ratio": float(row.p99_latency_ms) / max(float(base.p99_latency_ms), 1e-12),
            "attainment_delta": float(row.offered_attainment_pct) - float(base.offered_attainment_pct),
        })
    worst_relative_tail = max(relative, key=lambda row: row["p99_ratio"])
    worst_relative_attainment = min(relative, key=lambda row: row["attainment_delta"])
    lines += ["", safety_verdict,
              f"The largest measured tail degradation occurred for {worst_tail.method} at "
              f"{float(worst_tail.offered_ops_s):.0f} offered ops/s and {float(worst_tail.write_ratio_pct):.0f}% writes "
              f"(P99={float(worst_tail.p99_latency_ms):.3f} ms).",
              f"The lowest offered-load attainment occurred for {worst_attainment.method} at "
              f"{float(worst_attainment.offered_ops_s):.0f} offered ops/s and {float(worst_attainment.write_ratio_pct):.0f}% writes "
              f"({float(worst_attainment.offered_attainment_pct):.2f}%).",
              f"Relative to Baseline at the same offered load and write ratio, the worst maintenance-mode "
              f"P99 multiplier was {worst_relative_tail['p99_ratio']:.3f}× for {worst_relative_tail['method']} "
              f"at {worst_relative_tail['offered']:.0f} ops/s and {worst_relative_tail['ratio']:.0f}% writes.",
              f"The largest corresponding attainment change was {worst_relative_attainment['attainment_delta']:+.2f} "
              f"percentage points for {worst_relative_attainment['method']} at "
              f"{worst_relative_attainment['offered']:.0f} ops/s and {worst_relative_attainment['ratio']:.0f}% writes.", "",
              "The implementation uses logical tombstones followed by a one-second access "
              "grace period and per-node locking for physical unlink. These results validate that "
              "mechanism under the tested matrix; they do not establish a formal EBR/QSBR claim.", ""]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    print(output)


if __name__ == "__main__":
    main()
