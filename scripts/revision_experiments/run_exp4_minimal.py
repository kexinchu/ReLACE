#!/usr/bin/env python3
"""Run the minimum measurements needed for throughput and worker scaling plots.

The matrix intentionally reuses the existing 48-worker off/full measurements in
exp3-formal.  New measurements are:

* trace-only: 3 write ratios x 2 offered loads (24/48 workers respectively);
* worker sweep: off/trace/full at 16 and 32 workers, fixed at 2,000 ops/s and
  10% writes.

This is 12 new runs.  Each output row retains the offered load and worker count
so the two independent sweeps cannot accidentally be conflated.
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


def parse_notes(value):
    return dict(item.split("=", 1) for item in str(value).split(";") if "=" in item)


def successful_resource(path):
    try:
        return json.loads(path.read_text())["returncode"] == 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def configurations():
    configs = []
    for offered in (1000, 2000):
        for ratio in (5, 10, 15):
            configs.append(("offered", "trace", ratio, offered, 24 if offered == 1000 else 48))
    for workers in (16, 32):
        for mode in ("off", "trace", "full"):
            configs.append(("workers", mode, 10, 2000, workers))
    return configs


def binary(mode, ratio, offered, workers, minutes, warmup, run, config_id):
    writes = offered * ratio / 100
    args = [
        "taskset", "-c", "32-63", str(ROOT / "relance/build/test/test_ours"),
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
        "--delete_qps", f"{writes * .1:g}", "--foreground_threads", str(workers),
        "--maintenance_mode", mode, "--repair_cpu_core", "54",
    ]
    if mode == "full":
        args += ["--hardness_model_path", str(MODEL)]
    return args


def aggregate(raw, output):
    rows = []
    for metadata_path in sorted(raw.glob("*/metadata.json")):
        run = metadata_path.parent
        metadata = json.loads(metadata_path.read_text())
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
        generated = int(final["generated_ops"])
        completed = int(final["completed_ops"])
        wall = float(s["run_hours"]) * 3600
        rows.append({
            **metadata,
            "dataset": "LAION-10M",
            "achieved_ops_s": completed / wall,
            "generated_ops": generated,
            "completed_ops": completed,
            "dropped_ops": max(generated - completed, 0),
            "offered_attainment_pct": completed / max(generated, 1) * 100,
            "p95_latency_ms": float(s["p95_latency_ms"]),
            "p99_latency_ms": float(s["p99_latency_ms"]),
            "maintenance_budget_core_s_per_s": float(s["maintenance_budget_core_s_per_s"]),
            "peak_rss_gb": resource["peak_rss_bytes"] / 1e9,
            "trace_queue_max": max(int(x.get("trace_queue_size", 0) or 0) for x in minute),
            "max_retired_object_backlog": max(int(x.get("max_retired_object_backlog", 0) or 0) for x in minute),
            "max_pending_node_backlog": max(int(x.get("max_pending_node_backlog", 0) or 0) for x in minute),
            **{key: int(correctness[0][key]) for key in (
                "deleted_vertices_returned", "invalid_adjacency_references",
                "premature_id_reuse", "degree_bound_violations", "deadlocks_stalls",
            )},
        })
    if not rows:
        raise RuntimeError("no completed runs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--warmup-seconds", type=int, default=60)
    parser.add_argument("--label", default="formal")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--limit", type=int, help="run only the first N configurations (smoke use only)")
    args = parser.parse_args()
    raw = OUT / f"raw/exp4-minimal-{args.label}"
    if not args.aggregate_only:
        selected = configurations()[:args.limit] if args.limit else configurations()
        for sweep, mode, ratio, offered, workers in selected:
            config_id = f"{sweep}_{mode}_w{ratio}_o{offered}_t{workers}"
            run = raw / config_id
            metadata = {
                "sweep": sweep,
                "method": {"off": "Maintenance disabled", "trace": "Trace-only", "full": "Full ReLACE"}[mode],
                "maintenance_mode": mode,
                "config_id": config_id,
                "write_ratio_pct": ratio,
                "offered_ops_s": offered,
                "foreground_workers": workers,
            }
            command = binary(mode, ratio, offered, workers, args.minutes, args.warmup_seconds, run, config_id)
            wrapped = [sys.executable, str(MONITOR), "--samples", str(run / "resource.csv"),
                       "--summary", str(run / "resource.json"), "--", *command]
            if args.dry_run:
                print(" ".join(wrapped))
                continue
            run.mkdir(parents=True, exist_ok=True)
            complete = ((run / "summary.csv").is_file() and (run / "correctness.csv").is_file()
                        and successful_resource(run / "resource.json"))
            if complete and args.resume:
                print(f"skip complete run: {run}", flush=True)
                continue
            if complete:
                raise RuntimeError(f"completed run already exists (use --resume): {run}")
            if any(run.iterdir()) and not args.dry_run:
                raise RuntimeError(f"partial run directory requires inspection: {run}")
            (run / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            (run / "command.json").write_text(json.dumps(wrapped, indent=2) + "\n")
            print(f"start {config_id}", flush=True)
            with (run / "run.log").open("w") as log:
                subprocess.run(wrapped, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"complete {config_id}", flush=True)
    if not args.dry_run:
        aggregate(raw, OUT / f"processed/exp4-minimal-{args.label}.csv")


if __name__ == "__main__":
    main()
