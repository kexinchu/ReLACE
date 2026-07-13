#!/usr/bin/env python3
import argparse
import csv
import os
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("ROOT", DEFAULT_ROOT))
OUT_DIR = Path(os.environ.get("OUT_DIR", ROOT / "Results/NGFix-Fairness"))
PLAN = ROOT / "scripts/ngfix_fairness/ngfix_targeted_plan.csv"
RELACE_BIN = ROOT / "relance/build/test/test_ours"
NGFIX_BIN = ROOT / "NGFix/build/test/test_ngfix_online_rebuild_v2"
DATASETS = ["T2I-10M", "LAION-10M", "WebVid-8M"]

DS = {
    "T2I-10M": ("data/Text2Image10M/partial_rebuild.index", "data/Text2Image10M/partial_rebuild.index",
                "data/Text2Image10M/query.train.10M.fbin", "data/Text2Image10M/train.gt.bin",
                "data/Text2Image10M/train.gt.bin",
                "data/Text2Image10M/base.additional.10M.fbin", "data/Text2Image10M/query.train.10M.fbin",
                "data/Text2Image10M/train.gt.bin", "ip_float"),
    "LAION-10M": ("data/LAION10M/partial_build.index", "data/LAION10M/partial_build.index",
                  "data/LAION10M/query.test.8M.fbin", "data/LAION10M/test.gt.8M.bin",
                  "data/LAION10M/test.gt.8M.bin",
                  "data/LAION10M/base.additional.10M.fbin", "data/LAION10M/query.test.8M.fbin",
                  "data/LAION10M/test.gt.8M.bin", "l2_float"),
    "WebVid-8M": ("data/WebVid8M/webvid8M_HNSWBottom_M16_efC500_MEX48.index", "data/WebVid8M/webvid8M_HNSW_NGFix.index",
                  "data/WebVid8M/query.test.2M.fbin", "data/WebVid8M/test.gt.2M.bin",
                  "data/WebVid8M/test.gt.2M.bin",
                  "data/WebVid8M/base.additional.2.7M.fbin", "data/WebVid8M/query.train.2.5M.fbin",
                  "data/WebVid8M/train.gt.500k.bin", "ip_float"),
}


def log(msg):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(OUT_DIR / "targeted_monitor.log", "a") as fp:
        fp.write(line + "\n")


def read_plan():
    with open(PLAN, newline="") as fp:
        return list(csv.DictReader(fp))


def done(tag):
    p = OUT_DIR / "summaries" / f"{tag}.csv"
    return p.exists() and p.stat().st_size > 80


def active(tag):
    out = subprocess.check_output(["ps", "-eo", "args="], text=True)
    prefixes = (str(RELACE_BIN), str(NGFIX_BIN), "relance/build/test/test_ours",
                "NGFix/build/test/test_ngfix_online_rebuild_v2")
    return any(line.strip().startswith(prefixes) and tag in line for line in out.splitlines())


def nactive():
    out = subprocess.check_output(["ps", "-eo", "args="], text=True)
    prefixes = (str(RELACE_BIN), str(NGFIX_BIN), "relance/build/test/test_ours",
                "NGFix/build/test/test_ngfix_online_rebuild_v2")
    return sum(1 for line in out.splitlines() if line.strip().startswith(prefixes))


def start(tag, cmd):
    log_path = OUT_DIR / "logs" / f"{tag}.out"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    shell = "exec " + " ".join(shlex.quote(str(x)) for x in cmd)
    shell += f" > {shlex.quote(str(log_path))} 2>&1"
    subprocess.run(["setsid", "-f", "bash", "-c", shell], check=True)
    time.sleep(1)
    try:
        pid = subprocess.check_output(["pgrep", "-n", "-f", tag], text=True).strip()
    except subprocess.CalledProcessError:
        pid = "unknown"
    (OUT_DIR / "launcher_logs").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "launcher_logs" / f"setsid_{tag}.pid").write_text(pid + "\n")
    log(f"started {tag} pid={pid}")


def relace_tags(ds):
    return [f"{ds}_relace_default_s42", f"{ds}_relace_default_full_s42"]


def ensure_relace(ds, dry=False):
    if any(done(t) or active(t) for t in relace_tags(ds)):
        return False
    rb, _, q, gt, _, add, _, _, metric = [ROOT / x if i < 8 else x for i, x in enumerate(DS[ds])]
    tag = f"{ds}_relace_default_full_s42"
    cmd = [RELACE_BIN, "--dataset", ds, "--config_id", tag, "--seed", "42",
           "--base_index_path", rb, "--train_query_path", q, "--train_gt_path", gt,
           "--additional_vector_path", add, "--metric", metric, "--K", "10",
           "--duration_minutes", "300", "--result_dir", OUT_DIR, "--result_file", f"{tag}.minute.csv",
           "--run_summary_file", OUT_DIR / "summaries" / f"{tag}.csv",
           "--search_qps", "1000", "--insert_qps", "111.111111", "--delete_qps", "13.888889"]
    log(("dry " if dry else "") + f"start relace {tag}")
    if not dry:
        start(tag, cmd)
    return True


def ngfix_tags(ds, cfg, kind):
    return [f"{ds}_{cfg}_s42", f"{ds}_{cfg}_{kind}_s42"]


def ensure_ngfix(ds, row, kind, minutes, dry=False):
    if any(done(t) or active(t) for t in ngfix_tags(ds, row["config_id"], kind)):
        return False
    _, nb, q, _, ugt, add, rq, rgt, metric = [ROOT / x if i < 8 else x for i, x in enumerate(DS[ds])]
    tag = f"{ds}_{row['config_id']}_{kind}_s42"
    cmd = [NGFIX_BIN, "--dataset", ds, "--config_id", tag, "--seed", "42",
           "--base_index_path", nb, "--train_query_path", q, "--updated_gt_path", ugt,
           "--additional_vector_path", add, "--repair_query_path", rq, "--repair_gt_path", rgt,
           "--metric", metric, "--result_dir", OUT_DIR, "--K", "10", "--ef_search", "1000",
           "--rebuild_start_min", row["rebuild_interval"], "--total_test_min", str(minutes),
           "--pre_insert_count", "0", "--repair_query_count", row["repair_query_count"],
           "--repair_efC", row["repair_efC"], "--num_rebuild_threads", row["num_rebuild_threads"],
           "--mode", "1", "--run_summary_file", OUT_DIR / "summaries" / f"{tag}.csv",
           "--search_qps", "1000", "--insert_qps", "111.111111", "--delete_qps", "13.888889",
           "--throttle_level", row["throttle_level"], "--repair_batch_or_budget", row["repair_batch_or_budget"]]
    log(("dry " if dry else "") + f"start ngfix {tag}")
    if not dry:
        start(tag, cmd)
    return True


def t2i_ready(coarse):
    return any(done(t) for t in relace_tags("T2I-10M")) and all(
        any(done(t) or active(t) for t in ngfix_tags("T2I-10M", r["config_id"], "pilot")) for r in coarse
    )


def analyze_and_promote(plan, args):
    subprocess.run([str(ROOT / "scripts/ngfix_fairness/analyze_targeted.py"),
                    "--summary-dir", str(OUT_DIR / "summaries"),
                    "--out-dir", str(OUT_DIR)], check=True)
    q = OUT_DIR / "targeted_full_run_queue.csv"
    if not q.exists():
        return
    by_cfg = {r["config_id"]: r for r in plan}
    with open(q, newline="") as fp:
        for row in csv.DictReader(fp):
            if nactive() >= args.max_active:
                return
            cfg = by_cfg.get(row["config_id"])
            if not cfg:
                continue
            kind = "full" if row["action"] == "full" else "pilot"
            ensure_ngfix(row["dataset"], cfg, kind, 300 if kind == "full" else args.pilot_minutes, args.dry_run)
            time.sleep(args.start_delay_sec)


def once(args):
    plan = read_plan()
    coarse = [r for r in plan if r["stage"] == "coarse"]
    datasets = ["T2I-10M"] if not t2i_ready(coarse) else ["LAION-10M", "WebVid-8M"]

    for ds in datasets:
        if nactive() >= args.max_active:
            break
        if ensure_relace(ds, args.dry_run):
            time.sleep(args.start_delay_sec)

    for ds in datasets:
        for row in coarse:
            if nactive() >= args.max_active:
                break
            if ensure_ngfix(ds, row, "pilot", args.pilot_minutes, args.dry_run):
                time.sleep(args.start_delay_sec)
    all_relace = all(any(done(t) for t in relace_tags(ds)) for ds in DATASETS)
    all_pilots = all(any(done(t) for t in ngfix_tags(ds, r["config_id"], "pilot")) for ds in DATASETS for r in coarse)
    if all_relace and all_pilots:
        analyze_and_promote(plan, args)
    log(f"pass complete active={nactive()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval-min", type=int, default=30)
    ap.add_argument("--pilot-minutes", type=int, default=60)
    ap.add_argument("--max-active", type=int, default=8)
    ap.add_argument("--start-delay-sec", type=int, default=20)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    while True:
        try:
            once(args)
        except Exception as exc:
            log(f"ERROR {type(exc).__name__}: {exc}")
        if args.once:
            break
        time.sleep(args.interval_min * 60)


if __name__ == "__main__":
    main()
