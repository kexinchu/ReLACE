#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

DATASETS = ["T2I-10M", "LAION-10M", "WebVid-8M"]
COARSE = [
    "ngfix_i40_light_medium",
    "ngfix_i20_light_medium",
    "ngfix_i20_medium_medium",
    "ngfix_i10_medium_medium",
    "ngfix_i10_heavy_medium",
    "ngfix_i5_heavy_medium",
]
RECALL_FALLBACKS = ["ngfix_i5_unthrottled_medium", "ngfix_i10_heavy_large"]
BUDGET_FALLBACKS = ["ngfix_i40_light_small"]


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="") as fp:
        return list(csv.DictReader(fp))


def f(row, key, default=0.0):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def config_key(row):
    cid = row.get("config_id", "")
    for prefix in DATASETS:
        cid = cid.replace(prefix + "_", "")
    for suffix in ["_pilot_s42", "_full_s42", "_s42"]:
        cid = cid.replace(suffix, "")
    return cid


def best_relace(rows, ds):
    rel = [r for r in rows if r.get("dataset") == ds and r.get("method") == "ReLACE"]
    return max(rel, key=lambda r: f(r, "run_hours")) if rel else None


def choose_same_recall(relace, ngfix_rows):
    target = f(relace, "mean_recall_at_10")
    candidates = [dict(r) for r in ngfix_rows if config_key(r) in COARSE + RECALL_FALLBACKS]
    for r in candidates:
        r["recall_gap"] = abs(f(r, "mean_recall_at_10") - target)
    matched = [r for r in candidates if r["recall_gap"] <= 0.003]
    if matched:
        return min(matched, key=lambda r: (f(r, "p99_latency_ms"), f(r, "p999_latency_ms"))), None
    if not candidates:
        return None, RECALL_FALLBACKS[0]
    best = min(candidates, key=lambda r: r["recall_gap"])
    if f(best, "mean_recall_at_10") < target - 0.003:
        missing = [x for x in RECALL_FALLBACKS if x not in {config_key(r) for r in candidates}]
        if missing:
            return best, missing[0]
    return best, None


def choose_same_budget(relace, ngfix_rows):
    target = f(relace, "maintenance_budget_core_s_per_s")
    conservative = {
        "ngfix_i40_light_medium",
        "ngfix_i20_light_medium",
        "ngfix_i20_medium_medium",
        "ngfix_i10_medium_medium",
    }
    candidates = [dict(r) for r in ngfix_rows if config_key(r) in conservative | set(BUDGET_FALLBACKS)]
    eligible = [r for r in candidates if f(r, "maintenance_budget_core_s_per_s") <= 1.05 * target]
    if eligible:
        return max(eligible, key=lambda r: (f(r, "mean_recall_at_10"), -f(r, "p99_latency_ms"))), None
    if not candidates:
        return None, BUDGET_FALLBACKS[0]
    best = min(candidates, key=lambda r: abs(f(r, "maintenance_budget_core_s_per_s") - target))
    if f(best, "maintenance_budget_core_s_per_s") > 1.05 * target:
        missing = [x for x in BUDGET_FALLBACKS if x not in {config_key(r) for r in candidates}]
        if missing:
            return best, missing[0]
    return best, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-dir", default="Results/NGFix-Fairness/summaries")
    ap.add_argument("--out-dir", default="Results/NGFix-Fairness")
    args = ap.parse_args()

    summary_dir = Path(args.summary_dir)
    out_dir = Path(args.out_dir)
    rows = []
    for path in sorted(summary_dir.glob("*.csv")):
        rows.extend(read_csv(path))

    md = ["# Targeted NGFix Shortlist", ""]
    queue = []
    for ds in DATASETS:
        rel = best_relace(rows, ds)
        ngs = [r for r in rows if r.get("dataset") == ds and r.get("method") == "NGFix"]
        md.append(f"## {ds}")
        if not rel:
            md.append("- ReLACE full baseline is not complete yet.")
            md.append("")
            continue
        md.append(
            f"- ReLACE target: recall={f(rel, 'mean_recall_at_10'):.4f}, "
            f"budget={f(rel, 'maintenance_budget_core_s_per_s'):.3f}, "
            f"P99={f(rel, 'p99_latency_ms'):.3f} ms"
        )
        recall_pick, recall_fallback = choose_same_recall(rel, ngs)
        budget_pick, budget_fallback = choose_same_budget(rel, ngs)
        if recall_pick:
            md.append(
                f"- Same-recall candidate: `{config_key(recall_pick)}` "
                f"recall={f(recall_pick, 'mean_recall_at_10'):.4f}, "
                f"P99={f(recall_pick, 'p99_latency_ms'):.3f} ms"
            )
            queue.append({"dataset": ds, "panel": "same_recall", "config_id": config_key(recall_pick), "action": "full"})
        if recall_fallback:
            md.append(f"- Recall fallback pilot needed: `{recall_fallback}`")
            queue.append({"dataset": ds, "panel": "same_recall", "config_id": recall_fallback, "action": "pilot"})
        if budget_pick:
            md.append(
                f"- Same-budget candidate: `{config_key(budget_pick)}` "
                f"budget={f(budget_pick, 'maintenance_budget_core_s_per_s'):.3f}, "
                f"recall={f(budget_pick, 'mean_recall_at_10'):.4f}, "
                f"P99={f(budget_pick, 'p99_latency_ms'):.3f} ms"
            )
            queue.append({"dataset": ds, "panel": "same_budget", "config_id": config_key(budget_pick), "action": "full"})
        if budget_fallback:
            md.append(f"- Budget fallback pilot needed: `{budget_fallback}`")
            queue.append({"dataset": ds, "panel": "same_budget", "config_id": budget_fallback, "action": "pilot"})
        md.append("")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "targeted_shortlist.md").write_text("\n".join(md) + "\n")
    with open(out_dir / "targeted_full_run_queue.csv", "w", newline="") as fp:
        fields = ["dataset", "panel", "config_id", "action"]
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(queue)
    print(out_dir / "targeted_shortlist.md")


if __name__ == "__main__":
    main()
