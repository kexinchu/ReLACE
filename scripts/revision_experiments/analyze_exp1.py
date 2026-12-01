#!/usr/bin/env python3
"""Produce incremental component costs and an Experiment 1 answer sheet."""

import argparse, csv
from pathlib import Path

import pandas as pd

ORDER=["off","trace","score","repair","full"]

def notes(value):
    out={}
    for item in str(value).split(";"):
        if "=" in item:
            key,val=item.split("=",1); out[key]=val
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--out-dir",required=True); a=ap.parse_args()
    frame=pd.read_csv(a.input); frame["mode"]=frame.config_id.str.replace(r"_s\d+$","",regex=True)
    frame["_order"]=frame["mode"].map({x:i for i,x in enumerate(ORDER)}); frame=frame.sort_values("_order")
    if list(frame["mode"])!=ORDER: raise ValueError(f"expected {ORDER}, got {list(frame['mode'])}")
    parsed=[notes(x) for x in frame.notes]; output=[]
    for i,(_,r) in enumerate(frame.iterrows()):
        prev=None if i==0 else frame.iloc[i-1]
        generated=int(parsed[i].get("generated_searches",round(float(r.run_hours)*3600*950)))
        completed=int(parsed[i].get("completed_searches",round(float(r.goodput_qps)*float(r.run_hours)*3600)))
        dropped=int(parsed[i].get("dropped_searches",max(generated-completed,0)))
        generated_ops=int(parsed[i].get("generated_ops",round(float(r.run_hours)*3600*1000)))
        completed_ops=int(parsed[i].get("completed_ops",completed))
        dropped_ops=int(parsed[i].get("dropped_ops",max(generated_ops-completed_ops,0)))
        output.append({
          "mode":r["mode"],"avg_latency_ms":r.avg_latency_ms,"p95_latency_ms":r.p95_latency_ms,"p99_latency_ms":r.p99_latency_ms,
          "delta_p99_ms":0 if prev is None else r.p99_latency_ms-prev.p99_latency_ms,
          "mean_cpu_cores":r.mean_cpu_cores,"delta_cpu_cores":0 if prev is None else r.mean_cpu_cores-prev.mean_cpu_cores,
          "additional_memory_gb":r.additional_memory_gb,"goodput_qps":r.goodput_qps,
          "generated_searches":generated,"completed_searches":completed,"dropped_searches":dropped,
          "offered_attainment_pct":completed/max(generated,1)*100,
          "generated_ops":generated_ops,"completed_ops":completed_ops,"dropped_ops":dropped_ops,
          "achieved_ops_s":completed_ops/max(float(r.run_hours)*3600,1e-12),
          "total_offered_attainment_pct":completed_ops/max(generated_ops,1)*100,
          "trace_queue_p50":int(parsed[i].get("trace_queue_p50",0)),
          "trace_queue_p95":int(parsed[i].get("trace_queue_p95",0)),
          "trace_queue_max":int(parsed[i].get("trace_queue_max",0)),
          "skipped_traces":int(parsed[i].get("skipped_traces",0)),
          "repaired_queries":int(parsed[i].get("repaired",0)),
          "repair_edges_added":int(parsed[i].get("repair_edges_added",0)),
          "lock_wait_p95_us":float(parsed[i].get("lock_wait_p95_us",0)),
          "lock_wait_p99_us":float(parsed[i].get("lock_wait_p99_us",0)),
        })
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    with (out/"incremental_costs.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(output[0])); w.writeheader(); w.writerows(output)
    full=output[-1]
    lines=["# Experiment 1 analysis","","Incremental costs are relative to the preceding component mode.","",
      "| Mode | Avg ms | P95 ms | P99 ms | ΔP99 ms | CPU cores | ΔCPU | Extra memory GB | Achieved ops/s | Total attainment | Dropped ops |",
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in output:
        lines.append(f"| {r['mode']} | {r['avg_latency_ms']:.3f} | {r['p95_latency_ms']:.3f} | {r['p99_latency_ms']:.3f} | {r['delta_p99_ms']:+.3f} | {r['mean_cpu_cores']:.3f} | {r['delta_cpu_cores']:+.3f} | {r['additional_memory_gb']:.3f} | {r['achieved_ops_s']:.2f} | {r['total_offered_attainment_pct']:.2f}% | {r['dropped_ops']} |")
    # A one-percent tolerance avoids classifying scheduler boundary truncation
    # as overload while the exact dropped count remains visible in the table.
    verdict="kept up with" if full["total_offered_attainment_pct"]>=99.0 else "did not keep up with"
    lines += ["",f"Full ReLACE {verdict} the total offered rate: {full['completed_ops']:,}/{full['generated_ops']:,} operations completed ({full['total_offered_attainment_pct']:.2f}%)."]
    lines += ["", "Auxiliary pipeline metrics:", "",
      "| Mode | Queue P50 | Queue P95 | Queue max | Skipped traces | Repaired queries | Repair edges | Lock P95 us | Lock P99 us |",
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in output:
        lines.append(f"| {r['mode']} | {r['trace_queue_p50']} | {r['trace_queue_p95']} | {r['trace_queue_max']} | {r['skipped_traces']} | {r['repaired_queries']} | {r['repair_edges_added']} | {r['lock_wait_p95_us']:.3f} | {r['lock_wait_p99_us']:.3f} |")
    (out/"analysis.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__": main()
