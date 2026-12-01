#!/usr/bin/env python3
"""Run the fixed-32-worker offered-load and write-mix measurements.

The new matrix contains 27 runs: seven new 10%-write offered loads for each
of three modes, plus 5% and 15% write mixes at 1,600 ops/s.  The 2,000 ops/s,
10%-write, 32-worker rows are imported from the completed exp4 supplement.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Results/Revision-Experiments"
MONITOR = Path(__file__).with_name("monitor_run.py")
MODEL = ROOT / "Models/model_path/laion-10M/model_gbdt_2000.txt"
BINARY = OUT / "binaries/test_ours-formal-instrumented"
METHODS = {"off": "Maintenance disabled", "trace": "Trace-only", "full": "Full ReLACE"}
NEW_LOADS = (600, 800, 1000, 1200, 1400, 1600, 1800)


def parse_notes(value):
    return dict(item.split("=", 1) for item in str(value).split(";") if "=" in item)


def successful_resource(path):
    try:
        return json.loads(path.read_text())["returncode"] == 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def configurations():
    result = [(mode, 10, load) for load in NEW_LOADS for mode in METHODS]
    result += [(mode, ratio, 1600) for ratio in (5, 15) for mode in METHODS]
    return result


def binary(mode, ratio, offered, minutes, warmup, run, config_id, cpu_set):
    writes = offered * ratio / 100
    args = [
        # Use the archived formal binary so the reused 2,000 ops/s points and
        # all new points are code-identical even if the worktree is rebuilt.
        "taskset", "-c", cpu_set, str(BINARY),
        "--dataset", "LAION-10M", "--config_id", config_id, "--seed", "42",
        "--base_index_path", str(ROOT / "data/LAION10M/partial_build.index"),
        "--train_query_path", str(ROOT / "data/LAION10M/query.test.8M.fbin"),
        "--train_gt_path", str(ROOT / "data/LAION10M/test.gt.8M.bin"),
        "--additional_vector_path", str(ROOT / "data/LAION10M/base.additional.10M.fbin"),
        "--metric", "l2_float", "--K", "10", "--duration_minutes", str(minutes),
        "--warmup_seconds", str(warmup), "--result_dir", str(run),
        "--result_file", "minute.csv", "--run_summary_file", str(run / "summary.csv"),
        "--correctness_file", str(run / "correctness.csv"),
        "--search_qps", f"{offered - writes:g}", "--insert_qps", f"{writes * .9:g}",
        "--delete_qps", f"{writes * .1:g}", "--foreground_threads", "32",
        "--maintenance_mode", mode, "--repair_cpu_core", "54",
    ]
    if mode == "full":
        args += ["--hardness_model_path", str(MODEL)]
    return args


def aggregate_run(run, metadata):
    with (run / "summary.csv").open(newline="") as fp:
        summary = list(csv.DictReader(fp))
    with (run / "minute.csv").open(newline="") as fp:
        minute = list(csv.DictReader(fp))
    with (run / "correctness.csv").open(newline="") as fp:
        correctness = list(csv.DictReader(fp))
    resource = json.loads((run / "resource.json").read_text())
    if len(summary) != 1 or len(correctness) != 1 or not minute or resource["returncode"]:
        raise RuntimeError(f"incomplete run: {run}")
    s = summary[0]
    final = parse_notes(s["notes"])
    generated, completed = int(final["generated_ops"]), int(final["completed_ops"])
    wall = float(s["run_hours"]) * 3600
    return {
        **metadata, "dataset": "LAION-10M", "achieved_ops_s": completed / wall,
        "generated_ops": generated, "completed_ops": completed,
        "dropped_ops": max(generated - completed, 0),
        "offered_attainment_pct": completed / max(generated, 1) * 100,
        "p95_latency_ms": float(s["p95_latency_ms"]), "p99_latency_ms": float(s["p99_latency_ms"]),
        "maintenance_budget_core_s_per_s": float(s["maintenance_budget_core_s_per_s"]),
        "peak_rss_gb": resource["peak_rss_bytes"] / 1e9,
        "trace_queue_max": max(int(x.get("trace_queue_size", 0) or 0) for x in minute),
        "max_retired_object_backlog": max(int(x.get("max_retired_object_backlog", 0) or 0) for x in minute),
        "max_pending_node_backlog": max(int(x.get("max_pending_node_backlog", 0) or 0) for x in minute),
        **{key: int(correctness[0][key]) for key in (
            "deleted_vertices_returned", "invalid_adjacency_references", "premature_id_reuse",
            "degree_bound_violations", "deadlocks_stalls")},
    }


def aggregate(raw, reuse_path, output):
    rows = [aggregate_run(path.parent, json.loads(path.read_text()))
            for path in sorted(raw.glob("*/metadata.json"))]
    with reuse_path.open(newline="") as fp:
        reused = [r for r in csv.DictReader(fp) if r["offered_ops_s"] == "2000"
                  and r["write_ratio_pct"] == "10" and r["foreground_workers"] == "32"]
    if len(reused) != 3:
        raise RuntimeError(f"expected three reusable 2,000 ops/s rows in {reuse_path}, got {len(reused)}")
    for r in reused:
        r["source"] = "reused-exp4-supplement-formal"
        rows.append(r)
    if len(rows) != 30:
        raise RuntimeError(f"expected 30 aggregate rows (27 new + 3 reused), got {len(rows)}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=30)
    ap.add_argument("--warmup-seconds", type=int, default=60)
    ap.add_argument("--cpu-set", default="32-63")
    ap.add_argument("--label", default="formal")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--reuse", type=Path, default=OUT / "processed/exp4-minimal-supplement-formal.csv")
    a = ap.parse_args()
    raw = OUT / f"raw/offered-load-{a.label}"
    if not a.aggregate_only:
        selected = configurations()[:a.limit] if a.limit else configurations()
        for mode, ratio, offered in selected:
            config_id = f"fixed32_{mode}_w{ratio}_o{offered}"
            run = raw / config_id
            metadata = {"method": METHODS[mode], "maintenance_mode": mode, "config_id": config_id,
                        "write_ratio_pct": ratio, "offered_ops_s": offered,
                        "foreground_workers": 32, "source": "new-fixed32-sweep"}
            command = binary(mode, ratio, offered, a.minutes, a.warmup_seconds, run, config_id, a.cpu_set)
            wrapped = [sys.executable, str(MONITOR), "--samples", str(run / "resource.csv"),
                       "--summary", str(run / "resource.json"), "--", *command]
            if a.dry_run:
                print(" ".join(wrapped)); continue
            run.mkdir(parents=True, exist_ok=True)
            complete = ((run / "summary.csv").is_file() and (run / "correctness.csv").is_file()
                        and successful_resource(run / "resource.json"))
            if complete and a.resume:
                print(f"skip complete run: {run}", flush=True); continue
            if complete:
                raise RuntimeError(f"completed run already exists (use --resume): {run}")
            if any(run.iterdir()):
                raise RuntimeError(f"partial run directory requires inspection: {run}")
            (run / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            (run / "command.json").write_text(json.dumps(wrapped, indent=2) + "\n")
            print(f"start {config_id}", flush=True)
            with (run / "run.log").open("w") as log:
                subprocess.run(wrapped, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"complete {config_id}", flush=True)
    if not a.dry_run and a.limit is None:
        aggregate(raw, a.reuse, OUT / f"processed/offered-load-{a.label}.csv")


if __name__ == "__main__":
    main()
