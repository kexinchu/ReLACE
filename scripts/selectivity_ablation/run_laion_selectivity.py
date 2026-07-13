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
OUT = Path(os.environ.get("OUT_DIR", ROOT / "Results/ReLACE-Selectivity-LAION"))
BIN = ROOT / "relance/build/test/test_ours"

DATA = {
    "base": ROOT / "data/LAION10M/partial_build.index",
    "query": ROOT / "data/LAION10M/query.test.8M.fbin",
    "gt": ROOT / "data/LAION10M/test.gt.8M.bin",
    "additional": ROOT / "data/LAION10M/base.additional.10M.fbin",
    "model": ROOT / "Models/model_path/laion-10M/model_gbdt_2000.txt",
}

CONFIGS = {
    "oracle": ("oracle", "0.10"),
    "oracle_retry": ("oracle", "0.10"),
    "predicted": ("predicted", "0.965"),
    "random": ("random", "0.10"),
    "less_selective": ("less_selective", "0.95"),
    "more_selective": ("more_selective", "0.97"),
    "pred_t030": ("predicted", "0.30"),
    "pred_t050": ("predicted", "0.50"),
    "pred_t070": ("predicted", "0.70"),
    "pred_t090": ("predicted", "0.90"),
    "pred_t095": ("predicted", "0.95"),
    "pred_t096": ("predicted", "0.96"),
    "pred_t0965": ("predicted", "0.965"),
    "pred_t097": ("predicted", "0.97"),
    "pred_t0975": ("predicted", "0.975"),
    "pred_t098": ("predicted", "0.98"),
    "pred_t099": ("predicted", "0.99"),
    "pred_t0995": ("predicted", "0.995"),
}


def start(config_id, minutes, repair_interval, repair_topk, dry_run=False):
    mode, threshold = CONFIGS[config_id]
    tag = (
        f"LAION-10M_selectivity_{config_id}_"
        f"k{repair_interval}_top{repair_topk}_{minutes}m_s42"
    )
    log = OUT / "logs" / f"{tag}.out"
    summary = OUT / "summaries" / f"{tag}.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    summary.parent.mkdir(parents=True, exist_ok=True)
    (OUT / "launcher_logs").mkdir(parents=True, exist_ok=True)

    cmd = [
        str(BIN),
        "--dataset", "LAION-10M",
        "--config_id", tag,
        "--seed", "42",
        "--base_index_path", str(DATA["base"]),
        "--train_query_path", str(DATA["query"]),
        "--train_gt_path", str(DATA["gt"]),
        "--additional_vector_path", str(DATA["additional"]),
        "--metric", "l2_float",
        "--K", "10",
        "--duration_minutes", str(minutes),
        "--result_dir", str(OUT),
        "--result_file", f"{tag}.minute.csv",
        "--run_summary_file", str(summary),
        "--search_qps", "1000",
        "--insert_qps", "111.111111",
        "--delete_qps", "13.888889",
        "--param_k", str(repair_interval),
        "--param_t", "100",
        "--param_m", "4000",
        "--param_n", "4",
        "--repair_cpu_core", "8",
        "--repair_topk", str(repair_topk),
        "--selection_mode", mode,
        "--score_threshold", threshold,
    ]
    if mode in {"predicted", "less_selective", "more_selective"}:
        cmd.extend(["--hardness_model_path", str(DATA["model"])])

    shell = "exec " + " ".join(shlex.quote(x) for x in cmd)
    shell += f" > {shlex.quote(str(log))} 2>&1"
    if dry_run:
        print(shell)
        return
    subprocess.run(["setsid", "-f", "bash", "-c", shell], check=True)
    time.sleep(1)
    pid = subprocess.check_output(["pgrep", "-n", "-f", tag], text=True).strip()
    (OUT / "launcher_logs" / f"{tag}.pid").write_text(pid + "\n")
    print(f"{tag}: pid={pid} log={log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", choices=CONFIGS.keys())
    ap.add_argument("--minutes", type=int, default=60)
    ap.add_argument("--repair-interval", type=int, default=4)
    ap.add_argument("--repair-topk", type=int, default=100)
    ap.add_argument("--delay-sec", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    configs = args.config or list(CONFIGS)
    for i, cfg in enumerate(configs):
        start(cfg, args.minutes, args.repair_interval, args.repair_topk, args.dry_run)
        if i + 1 < len(configs) and not args.dry_run:
            time.sleep(args.delay_sec)


if __name__ == "__main__":
    main()
