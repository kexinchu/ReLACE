#!/usr/bin/env python3
"""Run the LAION concurrency/write-ratio stress matrix."""

import argparse, csv, json, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/"Results/Revision-Experiments"; MONITOR=Path(__file__).with_name("monitor_run.py")
RATIOS=(5,10,15,25); LOADS=(1000,2000); MODES=("off","full","repair")

def parse_notes(value):
    return dict(item.split("=",1) for item in str(value).split(";") if "=" in item)

def successful_resource(path):
    try: return json.loads(path.read_text())["returncode"] == 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError): return False

def binary(mode,ratio,offered,minutes,run):
    writes=offered*ratio/100; search=offered-writes; insert=writes*.9; delete=writes*.1
    args=["taskset","-c","32-63",str(ROOT/"relance/build/test/test_ours"),"--dataset","LAION-10M",
      "--config_id",f"{mode}_w{ratio}_o{offered}","--seed","42","--base_index_path",str(ROOT/"data/LAION10M/partial_build.index"),
      "--train_query_path",str(ROOT/"data/LAION10M/query.test.8M.fbin"),"--train_gt_path",str(ROOT/"data/LAION10M/test.gt.8M.bin"),
      "--additional_vector_path",str(ROOT/"data/LAION10M/base.additional.10M.fbin"),"--metric","l2_float","--K","10",
      "--duration_minutes",str(minutes),"--warmup_seconds","60","--result_dir",str(run),"--result_file","minute.csv",
      "--run_summary_file",str(run/"summary.csv"),"--correctness_file",str(run/"correctness.csv"),
      "--search_qps",f"{search:g}","--insert_qps",f"{insert:g}","--delete_qps",f"{delete:g}",
      "--foreground_threads",("24" if offered==1000 else "48"),"--maintenance_mode",mode,"--repair_cpu_core","54"]
    if mode in ("full","repair"): args += ["--hardness_model_path",str(ROOT/"Models/model_path/laion-10M/model_gbdt_2000.txt")]
    return args

def aggregate(raw,out):
    rows=[]
    for summary in sorted(raw.glob("*/summary.csv")):
        with summary.open(newline="") as fp: s=list(csv.DictReader(fp))
        with (summary.parent/"minute.csv").open(newline="") as fp: minute=list(csv.DictReader(fp))
        with (summary.parent/"correctness.csv").open(newline="") as fp: correctness=list(csv.DictReader(fp))
        resource=json.loads((summary.parent/"resource.json").read_text())
        if len(s)!=1 or len(correctness)!=1 or not minute or resource["returncode"]: raise RuntimeError(f"incomplete {summary.parent}")
        row=s[0]; config=row["config_id"].split("_"); mode=config[0]; ratio=int(config[1][1:]); offered=int(config[2][1:])
        final=parse_notes(row["notes"])
        wall=float(row["run_hours"])*3600
        completed=int(final["completed_ops"])
        generated=int(final["generated_ops"])
        completed_searches=int(final["completed_searches"])
        successful_inserts=int(final["successful_inserts"]); failed_inserts=int(final["failed_inserts"])
        successful_deletes=int(final["successful_deletes"]); failed_deletes=int(final["failed_deletes"])
        failed_updates=failed_inserts+failed_deletes
        rows.append({"dataset":"LAION-10M","method":{"off":"Baseline","full":"ReLACE","repair":"Repair-only"}[mode],
          "config_id":row["config_id"],"run_hours":float(row["run_hours"]),
          "delete_policy":final["delete_policy"],"id_allocator":final["id_allocator"],
          "write_ratio_pct":ratio,"offered_ops_s":offered,"achieved_ops_s":completed/wall,
          "generated_ops":generated,"completed_ops":completed,"dropped_ops":max(generated-completed,0),
          "completed_searches":completed_searches,"successful_inserts":successful_inserts,
          "successful_deletes":successful_deletes,"failed_inserts":failed_inserts,
          "failed_deletes":failed_deletes,
          "failed_updates":failed_updates,"offered_attainment_pct":completed/max(generated,1)*100,
          "p99_latency_ms":float(row["p99_latency_ms"]),"p95_latency_ms":float(row["p95_latency_ms"]),
          "maintenance_budget_core_s_per_s":float(row["maintenance_budget_core_s_per_s"]),"peak_rss_gb":resource["peak_rss_bytes"]/1e9,
          "lock_wait_p99_us":float(correctness[0]["lock_wait_p99_us"]),
          "max_lazy_delete_backlog":max((int(x.get("max_lazy_delete_backlog",0) or 0) for x in minute),default=0),
          "max_retired_object_backlog":max((int(x.get("max_retired_object_backlog",0) or 0) for x in minute),default=0),
          "max_pending_node_backlog":max((int(x.get("max_pending_node_backlog",0) or 0) for x in minute),default=0),
          **{key:int(correctness[0][key]) for key in ("deleted_vertices_returned","invalid_adjacency_references","premature_id_reuse","degree_bound_violations","deadlocks_stalls","total_graph_mutations")}})
    if not rows: raise RuntimeError("no completed runs")
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as fp: w=csv.DictWriter(fp,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--minutes",type=int,default=30); ap.add_argument("--label",default="formal")
    ap.add_argument("--write-ratio",type=int,action="append",choices=RATIOS); ap.add_argument("--offered",type=int,action="append",choices=LOADS)
    ap.add_argument("--mode",action="append",choices=MODES); ap.add_argument("--dry-run",action="store_true"); ap.add_argument("--aggregate-only",action="store_true"); ap.add_argument("--resume",action="store_true"); a=ap.parse_args()
    raw=OUT/f"raw/exp3-{a.label}"
    if not a.aggregate_only:
      for offered in a.offered or LOADS:
       for ratio in a.write_ratio or RATIOS:
        for mode in a.mode or MODES:
          run=raw/f"{mode}_w{ratio}_o{offered}"; run.mkdir(parents=True,exist_ok=True); b=binary(mode,ratio,offered,a.minutes,run)
          cmd=[sys.executable,str(MONITOR),"--samples",str(run/"resource.csv"),"--summary",str(run/"resource.json"),"--",*b]
          complete=((run/"summary.csv").is_file() and successful_resource(run/"resource.json")
                    and (run/"correctness.csv").is_file())
          if complete:
            if a.resume: print(f"skip complete run: {run}"); continue
            if not a.dry_run: raise RuntimeError(f"completed run already exists (use --resume): {run}")
          elif any(run.iterdir()) and not a.dry_run: raise RuntimeError(f"partial run directory requires inspection/removal: {run}")
          (run/"command.json").write_text(json.dumps(cmd,indent=2)+"\n")
          if a.dry_run: print(" ".join(cmd)); continue
          with (run/"run.log").open("w") as log: subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    if not a.dry_run: aggregate(raw,OUT/f"processed/exp3-{a.label}.csv")

if __name__=="__main__": main()
