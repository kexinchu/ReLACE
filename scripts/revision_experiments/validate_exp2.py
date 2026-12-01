#!/usr/bin/env python3
"""Validate completeness and numerical sanity of the resource-quality sweep."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ("T2I-10M", "LAION-10M", "WebVid-8M")
METHODS = ("ReLACE", "NGFix")
POINTS_PER_METHOD = 4


def note_int(notes, key):
    match = re.search(rf"(?:^|;){re.escape(key)}=(\d+)", str(notes))
    return int(match.group(1)) if match else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--minutes", type=float, default=30)
    args = ap.parse_args()

    frame = pd.read_csv(args.input)
    required = {
        "dataset", "method", "config_id", "mean_recall_at_10",
        "p95_latency_ms", "p99_latency_ms", "goodput_qps",
        "maintenance_budget_core_s_per_s", "run_hours", "notes",
    }
    missing = sorted(required - set(frame.columns))
    checks = {"required_columns": not missing}
    details = {"missing_columns": missing, "groups": {}}

    if not missing:
        numeric = [
            "mean_recall_at_10", "p95_latency_ms", "p99_latency_ms",
            "goodput_qps", "maintenance_budget_core_s_per_s", "run_hours",
        ]
        checks.update({
            "row_count": len(frame) == len(DATASETS) * len(METHODS) * POINTS_PER_METHOD,
            "datasets_exact": set(frame.dataset) == set(DATASETS),
            "methods_exact": set(frame.method) == set(METHODS),
            "unique_operating_points": not frame.duplicated(["dataset", "method", "config_id"]).any(),
            "finite_metrics": np.isfinite(frame[numeric].to_numpy(dtype=float)).all(),
            "recall_bounded": frame.mean_recall_at_10.between(0, 1).all(),
            "positive_latency_goodput_duration": (
                (frame[["p95_latency_ms", "p99_latency_ms", "goodput_qps", "run_hours"]] > 0).all().all()
            ),
            "measurement_duration": (
                frame.run_hours >= (args.minutes / 60.0) * 0.99).all(),
            "p99_not_below_p95": (frame.p99_latency_ms >= frame.p95_latency_ms).all(),
            "maintenance_executed": (frame.maintenance_budget_core_s_per_s > 0).all(),
            "maintenance_budget_within_cpuset": (
                frame.maintenance_budget_core_s_per_s <= 32.05).all(),
            "exact_recall_inputs": all(
                "gt_source=precomputed" in str(row.notes)
                and (note_int(row.notes, "gt_row_dim") or 0) >= 10
                and note_int(row.notes, "recall_k") == 10
                for row in frame.itertuples()),
            "thread_cpu_budget_basis": all(
                "maintenance_timer=thread_cpu" in str(notes)
                for notes in frame.notes),
        })
        for dataset in DATASETS:
            for method in METHODS:
                group = frame[(frame.dataset == dataset) & (frame.method == method)]
                details["groups"][f"{dataset}/{method}"] = {
                    "rows": len(group),
                    "expected_rows": POINTS_PER_METHOD,
                    "config_ids": group.config_id.tolist(),
                }
        checks["balanced_groups"] = all(
            item["rows"] == item["expected_rows"] for item in details["groups"].values()
        )

    report = {"ok": bool(checks) and all(bool(x) for x in checks.values()),
              "checks": checks, "details": details}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # pandas/numpy scalar booleans are not JSON serializable on every supported
    # Python/NumPy combination.  Convert scalar objects through ``item`` while
    # preserving ordinary Python values.
    encoded = json.dumps(
        report, indent=2,
        default=lambda value: value.item() if hasattr(value, "item") else str(value),
    )
    output.write_text(encoded + "\n")
    print(encoded)
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
