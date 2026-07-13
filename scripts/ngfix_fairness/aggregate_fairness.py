#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


DATASETS = ["T2I-10M", "LAION-10M", "WebVid-8M"]


def f(row, key, default=0.0):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def read_rows(path):
    with open(path, newline="") as fp:
        return list(csv.DictReader(fp))


def write_csv(path, rows, extra_fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset", "panel", "method", "config_id", "seed", "run_hours",
        "mean_recall_at_10", "avg_latency_ms", "p95_latency_ms",
        "p99_latency_ms", "p999_latency_ms", "goodput_qps",
        "maintenance_budget_core_s_per_s", "rebuild_interval",
        "throttle_level", "repair_batch_or_budget", "matched", "selected",
        "notes", "recall_gap", "budget_gap",
    ]
    if extra_fields:
        fields.extend(extra_fields)
    with open(path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def fmt(x, n=3):
    return f"{float(x):.{n}f}"


def select_same_recall(relace, candidates):
    target = f(relace, "mean_recall_at_10")
    for row in candidates:
        row["recall_gap"] = abs(f(row, "mean_recall_at_10") - target)
        row["matched"] = row["recall_gap"] <= 0.003
    eligible = [r for r in candidates if r["matched"]]
    if eligible:
        return min(eligible, key=lambda r: (f(r, "p99_latency_ms"), f(r, "p999_latency_ms"), f(r, "avg_latency_ms"))), True
    return min(candidates, key=lambda r: (r["recall_gap"], f(r, "p99_latency_ms"), f(r, "p999_latency_ms"))), False


def select_same_budget(relace, candidates):
    target = f(relace, "maintenance_budget_core_s_per_s")
    for row in candidates:
        row["budget_gap"] = f(row, "maintenance_budget_core_s_per_s") - target
        row["matched"] = f(row, "maintenance_budget_core_s_per_s") <= 1.05 * target
    eligible = [r for r in candidates if r["matched"]]
    if eligible:
        return max(eligible, key=lambda r: (f(r, "mean_recall_at_10"), -f(r, "p99_latency_ms"), -f(r, "p999_latency_ms"))), True
    return min(candidates, key=lambda r: (abs(f(r, "maintenance_budget_core_s_per_s") - target), -f(r, "mean_recall_at_10"))), False


def latex_table(selected):
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Matched operating points for ReLACE and NGFix.}")
    lines.append(r"\label{tab:ngfix-fairness}")
    lines.append(r"\begin{tabular}{llrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Dataset & Method & Recall@10 & Goodput & Avg & P95 & P99 & P99.9 \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{l}{\textbf{Panel A: Same recall@10}} \\")
    for ds in DATASETS:
        for row in selected.get((ds, "same_recall"), []):
            lines.append(
                f"{ds} & {row['method']} & {fmt(row['mean_recall_at_10'], 4)} & "
                f"{fmt(row['goodput_qps'], 1)} & "
                f"{fmt(row['avg_latency_ms'])} & {fmt(row['p95_latency_ms'])} & "
                f"{fmt(row['p99_latency_ms'])} & {fmt(row['p999_latency_ms'])} \\\\"
            )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{l}{\textbf{Panel B: Same maintenance budget}} \\")
    lines.append(r"Dataset & Method & Budget & Recall@10 & Avg & P95 & P99 & P99.9 \\")
    for ds in DATASETS:
        for row in selected.get((ds, "same_budget"), []):
            lines.append(
                f"{ds} & {row['method']} & {fmt(row['maintenance_budget_core_s_per_s'], 3)} & "
                f"{fmt(row['mean_recall_at_10'], 4)} & "
                f"{fmt(row['avg_latency_ms'])} & {fmt(row['p95_latency_ms'])} & "
                f"{fmt(row['p99_latency_ms'])} & {fmt(row['p999_latency_ms'])} \\\\"
            )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


def appendix_table(selected_ngfix):
    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{NGFix configurations used in matched-operating-point comparisons.}",
        r"\begin{tabular}{llllllrr}",
        r"\toprule",
        r"Dataset & Panel & Selected config & Rebuild & Throttle & Repair & Budget & Recall@10 \\",
        r"\midrule",
    ]
    for row in selected_ngfix:
        rows.append(
            f"{row['dataset']} & {row['panel']} & {row.get('config_id','')} & "
            f"{row.get('rebuild_interval','')} & "
            f"{row.get('throttle_level','')} & {row.get('repair_batch_or_budget','')} & "
            f"{fmt(row.get('maintenance_budget_core_s_per_s', 0), 3)} & "
            f"{fmt(row['mean_recall_at_10'], 4)} \\\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(rows)


def conclusion(selected):
    lines = []
    for ds in DATASETS:
        sr = selected.get((ds, "same_recall"), [])
        sb = selected.get((ds, "same_budget"), [])
        if len(sr) == 2:
            rel = next(r for r in sr if r["method"] == "ReLACE")
            ng = next(r for r in sr if r["method"] == "NGFix")
            red = (f(ng, "p99_latency_ms") - f(rel, "p99_latency_ms")) / max(f(ng, "p99_latency_ms"), 1e-9) * 100
            lines.append(f"At matched recall, ReLACE reduces P99 latency by {red:.1f}% over NGFix on {ds}.")
        if len(sb) == 2:
            rel = next(r for r in sb if r["method"] == "ReLACE")
            ng = next(r for r in sb if r["method"] == "NGFix")
            pp = (f(rel, "mean_recall_at_10") - f(ng, "mean_recall_at_10")) * 100
            lines.append(f"At matched maintenance budget, ReLACE improves mean recall@10 by {pp:.2f} percentage points on {ds}.")
    return " ".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rows = read_rows(args.input)
    out_dir = Path(args.out_dir)

    selected = {}
    recall_summary = []
    budget_summary = []
    appendix_rows = []

    for ds in DATASETS:
        relaces = [r for r in rows if r["dataset"] == ds and r["method"] == "ReLACE"]
        ngfixes = [r for r in rows if r["dataset"] == ds and r["method"] == "NGFix"]
        if not relaces or not ngfixes:
            continue
        relace = relaces[0]

        same_recall_ng, exact_recall = select_same_recall(relace, [dict(r) for r in ngfixes])
        same_budget_ng, exact_budget = select_same_budget(relace, [dict(r) for r in ngfixes])

        for panel, ng, exact, target_rows in [
            ("same_recall", same_recall_ng, exact_recall, recall_summary),
            ("same_budget", same_budget_ng, exact_budget, budget_summary),
        ]:
            rel_row = dict(relace)
            rel_row.update({"panel": panel, "matched": True, "selected": True})
            ng_row = dict(ng)
            ng_row.update({"panel": panel, "selected": True})
            if not exact:
                ng_row["notes"] = (ng_row.get("notes", "") + "; no exact match").strip("; ")
            selected[(ds, panel)] = [rel_row, ng_row]

            for cand in ngfixes:
                row = dict(cand)
                row["panel"] = panel
                if panel == "same_recall":
                    row["recall_gap"] = abs(f(row, "mean_recall_at_10") - f(relace, "mean_recall_at_10"))
                    row["matched"] = row["recall_gap"] <= 0.003
                else:
                    row["budget_gap"] = f(row, "maintenance_budget_core_s_per_s") - f(relace, "maintenance_budget_core_s_per_s")
                    row["matched"] = f(row, "maintenance_budget_core_s_per_s") <= 1.05 * f(relace, "maintenance_budget_core_s_per_s")
                row["selected"] = row["config_id"] == ng["config_id"]
                target_rows.append(row)

            appendix_rows.append(ng_row)

    write_csv(out_dir / "matched_recall_summary.csv", recall_summary)
    write_csv(out_dir / "matched_budget_summary.csv", budget_summary)
    selected_rows = []
    for ds in DATASETS:
        selected_rows.extend(selected.get((ds, "same_recall"), []))
        selected_rows.extend(selected.get((ds, "same_budget"), []))
    write_csv(out_dir / "selected_operating_points.csv", selected_rows)
    write_csv(out_dir / "appendix_ngfix_configs.csv", appendix_rows)
    (out_dir / "tab_ngfix_fairness.tex").write_text(latex_table(selected) + "\n")
    (out_dir / "appendix_ngfix_configs.tex").write_text(appendix_table(appendix_rows) + "\n")
    (out_dir / "evaluation_draft.txt").write_text(conclusion(selected) + "\n")

    print(f"Wrote summaries to {out_dir}")


if __name__ == "__main__":
    main()
