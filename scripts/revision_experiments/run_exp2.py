#!/usr/bin/env python3
"""Run the ReLACE/NGFix resource-quality sweep and aggregate summaries."""

import argparse, csv, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Results/Revision-Experiments"
MONITOR = Path(__file__).with_name("monitor_run.py")

DATASETS = {
    "T2I-10M": dict(base_relace="data/Text2Image10M/partial_rebuild.index", base_ngfix="data/Text2Image10M/partial_rebuild.index", query="data/Text2Image10M/query.train.10M.fbin", gt="data/Text2Image10M/train.gt.bin", add="data/Text2Image10M/base.additional.10M.fbin", model="Models/model_path/t2i-10M-v4/model_gbdt_2000.txt", metric="ip_float"),
    "LAION-10M": dict(base_relace="data/LAION10M/partial_build.index", base_ngfix="data/LAION10M/partial_build.index", query="data/LAION10M/query.test.8M.fbin", gt="data/LAION10M/test.gt.8M.bin", add="data/LAION10M/base.additional.10M.fbin", model="Models/model_path/laion-10M/model_gbdt_2000.txt", metric="l2_float"),
    # Both loaders consume the same on-disk graph format. Use one physical
    # initial graph for both methods so the frontier is not confounded by the
    # separately repaired webvid8M_HNSW_NGFix.index artifact.
    "WebVid-8M": dict(base_relace="data/WebVid8M/webvid8M_HNSWBottom_M16_efC500_MEX48.index", base_ngfix="data/WebVid8M/webvid8M_HNSWBottom_M16_efC500_MEX48.index", query="data/WebVid8M/query.test.2M.fbin", gt="data/WebVid8M/test.gt.2M.bin", add="data/WebVid8M/base.additional.2.7M.fbin", model="Models/model_path/webvid-8M/model_gbdt_2000.txt", metric="ip_float"),
}
RELACE = [
    # config, repair admission cap, workers, scheduler budget (ms/cycle), period (s)
    ("r_low", 25, 1, 25, 4), ("r_mid", 50, 2, 50, 4),
    ("r_default", 100, 4, 100, 4), ("r_high", 200, 8, 250, 2),
]
NGFIX = [
    # Every period is shorter than the 30-minute formal window so each point
    # executes maintenance at least once (and shorter periods spend more).
    ("n_low", 20, 4, 250000, 500), ("n_mid", 15, 8, 500000, 800),
    ("n_high", 10, 16, 1000000, 1200), ("n_max", 5, 32, 2000000, 1500),
]

def successful_resource(path):
    try: return json.loads(path.read_text())["returncode"] == 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError): return False

def checked_paths(ds):
    cfg = DATASETS[ds]
    for key in ("base_relace", "base_ngfix", "query", "gt", "add", "model"):
        if not (ROOT / cfg[key]).is_file(): raise FileNotFoundError(ROOT / cfg[key])
    return cfg

def wrap(binary, run):
    return [sys.executable, str(MONITOR), "--samples", str(run/"resource.csv"), "--summary", str(run/"resource.json"), "--", *binary]

def relace_cmd(ds, cfg, name, topk, workers, budget_ms, interval, minutes, run):
    return ["taskset", "-c", "32-63", str(ROOT/"relance/build/test/test_ours"),
      "--dataset", ds, "--config_id", name, "--seed", "42", "--base_index_path", str(ROOT/cfg["base_relace"]),
      "--train_query_path", str(ROOT/cfg["query"]), "--train_gt_path", str(ROOT/cfg["gt"]),
      "--additional_vector_path", str(ROOT/cfg["add"]), "--hardness_model_path", str(ROOT/cfg["model"]),
      "--metric", cfg["metric"], "--K", "10", "--duration_minutes", str(minutes), "--warmup_seconds", "60",
      "--result_dir", str(run), "--result_file", "minute.csv", "--run_summary_file", str(run/"summary.csv"),
      # Keep the vector set fixed so the supplied exhaustive GT remains exact.
      "--search_qps", "1000", "--insert_qps", "0", "--delete_qps", "0", "--foreground_threads", "24",
      "--maintenance_mode", "full", "--repair_cpu_core", "54", "--repair_topk", str(topk),
      "--repair_workers", str(workers), "--scheduler_budget_ms", str(budget_ms), "--param_k", str(interval)]

def ngfix_cmd(ds, cfg, name, rebuild, threads, count, efc, minutes, run):
    # The same static GT is used by both methods. No unavailable, method-specific
    # "updated GT" artifact is silently substituted.
    return ["taskset", "-c", "32-63", str(ROOT/"NGFix/build/test/test_ngfix_online_rebuild_v2"),
      "--dataset", ds, "--config_id", name, "--seed", "42", "--base_index_path", str(ROOT/cfg["base_ngfix"]),
      "--train_query_path", str(ROOT/cfg["query"]), "--updated_gt_path", str(ROOT/cfg["gt"]),
      "--additional_vector_path", str(ROOT/cfg["add"]), "--repair_query_path", str(ROOT/cfg["query"]),
      "--repair_gt_path", str(ROOT/cfg["gt"]), "--metric", cfg["metric"], "--result_dir", str(run),
      "--K", "10", "--ef_search", "1000", "--rebuild_start_min", str(rebuild), "--total_test_min", str(minutes),
      "--pre_insert_count", "0", "--repair_query_count", str(count), "--repair_efC", str(efc),
      "--num_rebuild_threads", str(threads), "--mode", "1", "--run_summary_file", str(run/"summary.csv"),
      "--search_qps", "1000", "--insert_qps", "0", "--delete_qps", "0", "--foreground_threads", "24",
      "--throttle_level", f"threads-{threads}", "--repair_batch_or_budget", f"q{count}-ef{efc}"]

def aggregate(raw, output):
    rows=[]
    for path in sorted(raw.glob("*/*/summary.csv")):
        with path.open(newline="") as fp: current=list(csv.DictReader(fp))
        if len(current)!=1: raise RuntimeError(f"bad summary {path}")
        resource=json.loads((path.parent/"resource.json").read_text())
        if resource["returncode"]: raise RuntimeError(f"failed {path.parent}")
        row=current[0]; row["peak_rss_gb"]=resource["peak_rss_bytes"]/1e9; rows.append(row)
    if not rows: raise RuntimeError("no completed runs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--minutes",type=int,default=30); ap.add_argument("--label",default="formal")
    ap.add_argument("--dataset",action="append",choices=DATASETS); ap.add_argument("--method",choices=["ReLACE","NGFix","both"],default="both")
    ap.add_argument("--dry-run",action="store_true"); ap.add_argument("--aggregate-only",action="store_true"); ap.add_argument("--resume",action="store_true"); a=ap.parse_args()
    raw=OUT/f"raw/exp2-{a.label}"
    if not a.aggregate_only:
      for ds in a.dataset or DATASETS:
        cfg=checked_paths(ds)
        configs=[]
        if a.method in ("ReLACE","both"): configs += [(n,relace_cmd(ds,cfg,n,k,w,b,i,a.minutes,raw/ds/n)) for n,k,w,b,i in RELACE]
        if a.method in ("NGFix","both"): configs += [(n,ngfix_cmd(ds,cfg,n,r,t,q,e,a.minutes,raw/ds/n)) for n,r,t,q,e in NGFIX]
        for name,binary in configs:
          run=raw/ds/name; run.mkdir(parents=True,exist_ok=True); cmd=wrap(binary,run)
          complete=(run/"summary.csv").is_file() and successful_resource(run/"resource.json")
          if complete:
            if a.resume: print(f"skip complete run: {run}"); continue
            if not a.dry_run: raise RuntimeError(f"completed run already exists (use --resume): {run}")
          elif any(run.iterdir()) and not a.dry_run: raise RuntimeError(f"partial run directory requires inspection/removal: {run}")
          (run/"command.json").write_text(json.dumps(cmd,indent=2)+"\n")
          if a.dry_run: print(" ".join(cmd)); continue
          with (run/"run.log").open("w") as log: subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    if not a.dry_run: aggregate(raw,OUT/f"processed/exp2-{a.label}.csv")

if __name__=="__main__": main()
