#!/usr/bin/env python3
import argparse
import csv
import os
import shlex
import subprocess
import time
from pathlib import Path


DEFAULT_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("ROOT", DEFAULT_ROOT))
OUT_DIR = Path(os.environ.get("OUT_DIR", ROOT / "Results/NGFix-Fairness"))
BIN = ROOT / "NGFix/build/test/test_ngfix_online_rebuild_v2"

WORKLOAD = {
    "search_qps": "1000",
    "insert_qps": "111.111111",
    "delete_qps": "13.888889",
}

DATASETS = {
    "T2I-10M": {
        "base": ROOT / "data/Text2Image10M/partial_rebuild.index",
        "query": ROOT / "data/Text2Image10M/query.train.10M.fbin",
        "updated_gt": ROOT / "data/Text2Image10M/train.gt.bin",
        "additional": ROOT / "data/Text2Image10M/base.additional.10M.fbin",
        "repair_query": ROOT / "data/Text2Image10M/query.train.10M.fbin",
        "repair_gt": ROOT / "data/Text2Image10M/train.gt.bin",
        "metric": "ip_float",
    },
    "LAION-10M": {
        "base": ROOT / "data/LAION10M/partial_build.index",
        "query": ROOT / "data/LAION10M/query.test.8M.fbin",
        "updated_gt": ROOT / "data/LAION10M/test.gt.8M.bin",
        "additional": ROOT / "data/LAION10M/base.additional.10M.fbin",
        "repair_query": ROOT / "data/LAION10M/query.test.8M.fbin",
        "repair_gt": ROOT / "data/LAION10M/test.gt.8M.bin",
        "metric": "l2_float",
    },
    "WebVid-8M": {
        "base": ROOT / "data/WebVid8M/webvid8M_HNSW_NGFix.index",
        "query": ROOT / "data/WebVid8M/query.test.2M.fbin",
        "updated_gt": ROOT / "data/WebVid8M/test.gt.2M.bin",
        "additional": ROOT / "data/WebVid8M/base.additional.2.7M.fbin",
        "repair_query": ROOT / "data/WebVid8M/query.train.2.5M.fbin",
        "repair_gt": ROOT / "data/WebVid8M/train.gt.500k.bin",
        "metric": "ip_float",
    },
}


def read_plan(path, stages):
    with open(path, newline="") as fp:
        rows = list(csv.DictReader(fp))
    if stages:
        wanted = set(stages)
        rows = [r for r in rows if r["stage"] in wanted]
    return rows


def start_job(dataset, row, run_minutes, dry_run):
    ds = DATASETS[dataset]
    tag = f"{dataset}_{row['config_id']}_s42"
    log = OUT_DIR / "logs" / f"{tag}.out"
    summary = OUT_DIR / "summaries" / f"{tag}.csv"
    pidfile = OUT_DIR / "launcher_logs" / f"setsid_{tag}.pid"
    for p in [log.parent, summary.parent, pidfile.parent]:
        p.mkdir(parents=True, exist_ok=True)

    minutes = str(run_minutes or row["run_minutes"])
    cmd = [
        str(BIN),
        "--dataset", dataset,
        "--config_id", tag,
        "--seed", "42",
        "--base_index_path", str(ds["base"]),
        "--train_query_path", str(ds["query"]),
        "--updated_gt_path", str(ds["updated_gt"]),
        "--additional_vector_path", str(ds["additional"]),
        "--repair_query_path", str(ds["repair_query"]),
        "--repair_gt_path", str(ds["repair_gt"]),
        "--metric", ds["metric"],
        "--result_dir", str(OUT_DIR),
        "--K", "10",
        "--ef_search", "1000",
        "--rebuild_start_min", row["rebuild_interval"],
        "--total_test_min", minutes,
        "--pre_insert_count", "0",
        "--repair_query_count", row["repair_query_count"],
        "--repair_efC", row["repair_efC"],
        "--num_rebuild_threads", row["num_rebuild_threads"],
        "--mode", "1",
        "--run_summary_file", str(summary),
        "--search_qps", WORKLOAD["search_qps"],
        "--insert_qps", WORKLOAD["insert_qps"],
        "--delete_qps", WORKLOAD["delete_qps"],
        "--throttle_level", row["throttle_level"],
        "--repair_batch_or_budget", row["repair_batch_or_budget"],
    ]
    shell_cmd = f"setsid -f bash -c {shlex.quote('exec ' + ' '.join(shlex.quote(x) for x in cmd) + f' > {shlex.quote(str(log))} 2>&1')}"
    if dry_run:
        print(shell_cmd)
        return None
    subprocess.run(shell_cmd, shell=True, check=True)
    time.sleep(1)
    pid = subprocess.check_output(["pgrep", "-n", "-f", tag], text=True).strip()
    pidfile.write_text(pid + "\n")
    print(f"{tag}: pid={pid} log={log}")
    return pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="T2I-10M", choices=DATASETS.keys())
    ap.add_argument("--plan", default=str(ROOT / "scripts/ngfix_fairness/ngfix_targeted_plan.csv"))
    ap.add_argument("--stage", action="append", help="stage to run; repeatable")
    ap.add_argument("--config", action="append", help="specific config_id to run; repeatable")
    ap.add_argument("--run-minutes", type=int, default=None)
    ap.add_argument("--delay-sec", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = read_plan(args.plan, args.stage)
    if args.config:
        wanted = set(args.config)
        rows = [r for r in rows if r["config_id"] in wanted]
    for i, row in enumerate(rows):
        start_job(args.dataset, row, args.run_minutes, args.dry_run)
        if i + 1 < len(rows) and not args.dry_run:
            time.sleep(args.delay_sec)


if __name__ == "__main__":
    main()
