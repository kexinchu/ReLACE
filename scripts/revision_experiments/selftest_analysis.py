#!/usr/bin/env python3
"""Deterministic sanity checks for frontier and operating-point analysis."""

import importlib.util
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    selector = load("select_operating_points")
    plotting = load("plot_results")
    rows = []
    for dataset in ("T2I-10M", "LAION-10M", "WebVid-8M"):
        for method, recall_shift in (("ReLACE", 0.0), ("NGFix", 0.02)):
            for i, (budget, p99, recall) in enumerate(
                    ((1, 20, .80), (2, 18, .85), (3, 19, .84), (4, 16, .90))):
                rows.append({
                    "dataset": dataset, "method": method,
                    "config_id": f"{method[0]}{i}",
                    "mean_recall_at_10": recall - recall_shift,
                    "p95_latency_ms": p99 - 2,
                    "p99_latency_ms": p99 + (method == "NGFix"),
                    "maintenance_budget_core_s_per_s": budget * (1.02 if method == "NGFix" else 1),
                })
    frame = pd.DataFrame(rows)
    selected = selector.selected_rows(frame)
    assert len(selected) == 18
    for dataset in frame.dataset.unique():
        points = [row for row in selected if row["dataset"] == dataset]
        assert [row["operating_point"] for row in points].count("equal_maintenance_budget") == 2
        assert [row["operating_point"] for row in points].count("equal_p99_bound") == 2
        assert [row["operating_point"] for row in points].count("lowest_budget") == 2
        assert all(row["matched"] for row in points)
    group = frame[(frame.dataset == "T2I-10M") & (frame.method == "ReLACE")]
    frontier = plotting.pareto(group, "maintenance_budget_core_s_per_s", "mean_recall_at_10")
    assert list(frontier.config_id) == ["R0", "R1", "R3"]
    print("analysis self-test: PASS")


if __name__ == "__main__":
    main()
