#!/usr/bin/env python3
"""Run/aggregate Experiment 1 component ablations serially on LAION-10M."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "relance/build/test/test_ours"
MONITOR = Path(__file__).with_name("monitor_run.py")
OUT = ROOT / "Results/Revision-Experiments"
MODES = ["off", "trace", "score", "repair", "full"]


def successful_resource(path):
    try:
        return json.loads(path.read_text())["returncode"] == 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def command(mode, minutes, warmup, cpu_set, foreground_threads, repair_core, seed, run_dir):
    config = f"{mode}_s{seed}"
    binary = [
        "taskset", "-c", cpu_set, str(BIN),
        "--dataset", "LAION-10M", "--config_id", config, "--seed", str(seed),
        "--base_index_path", str(ROOT / "data/LAION10M/partial_build.index"),
        "--train_query_path", str(ROOT / "data/LAION10M/query.test.8M.fbin"),
        "--train_gt_path", str(ROOT / "data/LAION10M/test.gt.8M.bin"),
        "--additional_vector_path", str(ROOT / "data/LAION10M/base.additional.10M.fbin"),
        "--metric", "l2_float", "--K", "10",
        "--duration_minutes", str(minutes), "--warmup_seconds", str(warmup),
        "--result_dir", str(run_dir), "--result_file", "minute.csv",
        "--run_summary_file", str(run_dir / "summary.csv"),
        # 1,000 total offered operations/s at the requested 95:5 split.
        "--search_qps", "950", "--insert_qps", "50", "--delete_qps", "0",
        "--foreground_threads", str(foreground_threads),
        "--maintenance_mode", mode, "--repair_cpu_core", str(repair_core),
    ]
    if mode in {"score", "repair", "full"}:
        binary += ["--hardness_model_path", str(ROOT / "Models/model_path/laion-10M/model_gbdt_2000.txt")]
    return [
        sys.executable, str(MONITOR), "--samples", str(run_dir / "resource.csv"),
        "--summary", str(run_dir / "resource.json"), "--", *binary,
    ]


def aggregate(raw, output):
    rows = []
    summaries = sorted(raw.glob("*/summary.csv"), key=lambda p: MODES.index(p.parent.name.rsplit("_s", 1)[0]))
    for summary in summaries:
        with summary.open(newline="") as fp:
            run_rows = list(csv.DictReader(fp))
        if len(run_rows) != 1:
            raise RuntimeError(f"expected one summary row in {summary}")
        row = run_rows[0]
        resource = json.loads((summary.parent / "resource.json").read_text())
        if resource["returncode"] != 0:
            raise RuntimeError(f"failed run: {summary.parent}")
        with (summary.parent / "resource.csv").open(newline="") as fp:
            samples = list(csv.DictReader(fp))
        measurement_seconds = float(row["run_hours"]) * 3600.0
        last_elapsed = float(samples[-1]["elapsed_s"])
        measured = [s for s in samples if float(s["elapsed_s"]) >= last_elapsed - measurement_seconds]
        row.update({
            "mean_cpu_cores": sum(float(s["cpu_cores"]) for s in measured) / len(measured),
            "mean_rss_gb": sum(float(s["rss_bytes"]) for s in measured) / len(measured) / 1e9,
            "peak_rss_gb": resource["peak_rss_bytes"] / 1e9,
            "wall_seconds": resource["wall_seconds"],
        })
        rows.append(row)
    if not rows:
        raise RuntimeError(f"no completed runs under {raw}")
    output.parent.mkdir(parents=True, exist_ok=True)
    baseline_rss = float(next(row for row in rows if row["config_id"].startswith("off_"))["peak_rss_gb"])
    for row in rows:
        row["additional_memory_gb"] = max(0.0, float(row["peak_rss_gb"]) - baseline_rss)
    fields = list(rows[0])
    with output.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=30)
    ap.add_argument("--warmup-seconds", type=int, default=60)
    ap.add_argument("--cpu-set", default="32-63")
    ap.add_argument("--foreground-threads", type=int, default=24)
    ap.add_argument("--repair-core", type=int, default=54)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--label", default="formal", help="separates formal and smoke raw data")
    ap.add_argument("--mode", action="append", choices=MODES)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip only runs with successful summary and resource files")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    raw = OUT / f"raw/exp1-{args.label}"
    if not args.aggregate_only:
        for mode in args.mode or MODES:
            run_dir = raw / f"{mode}_s{args.seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            complete = ((run_dir / "summary.csv").is_file()
                        and successful_resource(run_dir / "resource.json"))
            if complete:
                if args.resume:
                    print(f"skip complete run: {run_dir}")
                    continue
                if not args.dry_run:
                    raise RuntimeError(f"completed run already exists (use --resume): {run_dir}")
            elif any(run_dir.iterdir()) and not args.dry_run:
                raise RuntimeError(f"partial run directory requires inspection/removal: {run_dir}")
            cmd = command(mode, args.minutes, args.warmup_seconds, args.cpu_set,
                          args.foreground_threads, args.repair_core, args.seed, run_dir)
            (run_dir / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
            if args.dry_run:
                print(" ".join(cmd)); continue
            with (run_dir / "run.log").open("w") as log:
                subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not args.dry_run:
        aggregate(raw, OUT / f"processed/exp1-{args.label}.csv")


if __name__ == "__main__":
    main()
