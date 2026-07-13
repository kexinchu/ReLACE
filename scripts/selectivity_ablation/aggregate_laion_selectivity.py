#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path


ORDER = ["oracle", "predicted", "random", "less_selective", "more_selective"]
LABEL = {
    "oracle": "Oracle",
    "predicted": "Predicted score",
    "random": "Random",
    "less_selective": "Less selective",
    "more_selective": "More selective",
}


def as_float(row, key, default=0.0):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def parse_notes(notes):
    out = {}
    for key in ["selection", "threshold", "candidates", "enqueued", "repaired"]:
        m = re.search(rf"(?:^|;){key}=([^;]+)", notes or "")
        if m:
            out[key] = m.group(1)
    return out


def infer_policy(row, parsed):
    mode = parsed.get("selection") or row.get("throttle_level") or ""
    config = row.get("config_id", "")
    if "less_selective" in config:
        return "less_selective"
    if "more_selective" in config:
        return "more_selective"
    if "random" in config:
        return "random"
    if "oracle" in config:
        return "oracle"
    if mode == "predicted":
        return "predicted"
    return mode or config


def read_summary(path):
    with open(path, newline="") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        return None
    row = rows[-1]
    parsed = parse_notes(row.get("notes", ""))
    policy = infer_policy(row, parsed)
    candidates = as_int(parsed.get("candidates"))
    enqueued = as_int(parsed.get("enqueued"))
    repaired = as_int(parsed.get("repaired"))
    threshold = float(parsed.get("threshold", row.get("score_threshold", 0.0)) or 0.0)
    enqueued_rate = enqueued / candidates if candidates else 0.0
    repair_rate = repaired / candidates if candidates else 0.0
    skipped_rate = 1.0 - enqueued_rate if candidates else 0.0
    row.update({
        "policy": policy,
        "policy_label": LABEL.get(policy, policy),
        "score_threshold": threshold,
        "selection_candidates": candidates,
        "enqueued_for_repair": enqueued,
        "repaired_queries": repaired,
        "enqueued_per_candidate": enqueued_rate,
        "repaired_per_candidate": repair_rate,
        "skipped_candidate_fraction": skipped_rate,
    })
    return row


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}"


def write_csv(path, rows):
    fields = [
        "dataset", "policy", "policy_label", "score_threshold", "config_id",
        "seed", "run_hours", "mean_recall_at_10", "avg_latency_ms",
        "p95_latency_ms", "p99_latency_ms", "p999_latency_ms", "goodput_qps",
        "maintenance_budget_core_s_per_s", "selection_candidates",
        "enqueued_for_repair", "repaired_queries", "enqueued_per_candidate",
        "repaired_per_candidate", "skipped_candidate_fraction", "notes",
    ]
    with open(path, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def latex_table(rows):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Repair selectivity ablation on LAION-10M. All metrics are measured over the full dynamic run.}",
        r"\label{tab:repair-selectivity-ablation}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Policy & Thr. & Recall@10 & Budget & Repairs & Avg & P99 & P99.9 & Goodput & Skipped \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['policy_label']} & {fmt(row['score_threshold'], 3)} & "
            f"{fmt(row['mean_recall_at_10'], 4)} & "
            f"{fmt(row['maintenance_budget_core_s_per_s'], 3)} & "
            f"{int(row['repaired_queries'])} & "
            f"{fmt(row['avg_latency_ms'], 2)} & {fmt(row['p99_latency_ms'], 2)} & "
            f"{fmt(row['p999_latency_ms'], 2)} & "
            f"{fmt(row['goodput_qps'], 1)} & "
            f"{100 * float(row['skipped_candidate_fraction']):.1f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def draft(rows):
    by_policy = {row["policy"]: row for row in rows}
    pred = by_policy.get("predicted")
    rand = by_policy.get("random")
    oracle = by_policy.get("oracle")
    if not pred:
        return ""
    parts = []
    saved = 100 * float(pred["skipped_candidate_fraction"])
    parts.append(
        f"On LAION-10M, score-guided selective repair filters out {saved:.1f}% "
        f"of scored candidates before they enter the repair heap."
    )
    if rand:
        recall_pp = (as_float(pred, "mean_recall_at_10") - as_float(rand, "mean_recall_at_10")) * 100
        budget_delta = as_float(pred, "maintenance_budget_core_s_per_s") - as_float(rand, "maintenance_budget_core_s_per_s")
        parts.append(
            f"Compared with random selection, predicted-score selection changes recall by "
            f"{recall_pp:+.2f} percentage points at a budget difference of {budget_delta:+.3f} core-s/s."
        )
    if oracle:
        gap = (as_float(oracle, "mean_recall_at_10") - as_float(pred, "mean_recall_at_10")) * 100
        parts.append(
            f"The oracle upper bound is {gap:.2f} percentage points above the predicted policy."
        )
    return " ".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-dir", default="Results/ReLACE-Selectivity-LAION/summaries")
    parser.add_argument("--out-dir", default="Results/ReLACE-Selectivity-LAION")
    parser.add_argument("--minutes", type=int)
    args = parser.parse_args()

    summary_dir = Path(args.summary_dir)
    rows = []
    for path in sorted(summary_dir.glob("LAION-10M_selectivity_*.csv")):
        if args.minutes and f"_{args.minutes}m_" not in path.name:
            continue
        row = read_summary(path)
        if row:
            rows.append(row)
    rows.sort(key=lambda r: ORDER.index(r["policy"]) if r["policy"] in ORDER else 99)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.minutes}m" if args.minutes else ""
    write_csv(out_dir / f"selectivity_ablation_summary{suffix}.csv", rows)
    (out_dir / f"tab_selectivity_ablation_laion{suffix}.tex").write_text(latex_table(rows) + "\n")
    (out_dir / f"selectivity_ablation_draft{suffix}.txt").write_text(draft(rows) + "\n")
    print(f"Wrote {len(rows)} rows to {out_dir}")


if __name__ == "__main__":
    main()
