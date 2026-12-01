#!/usr/bin/env python3
"""Validate completeness and component invariants for Experiment 1."""

import argparse, csv, json, re
from pathlib import Path

MODES = ["off", "trace", "score", "repair", "full"]

def note_int(notes, key):
    match = re.search(rf"(?:^|;){re.escape(key)}=(\d+)", notes)
    return int(match.group(1)) if match else None

def note_float(notes, key):
    match = re.search(rf"(?:^|;){re.escape(key)}=([0-9]+(?:\.[0-9]+)?)", notes)
    return float(match.group(1)) if match else None

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--raw",required=True); ap.add_argument("--minutes",type=int,required=True)
    ap.add_argument("--require-instrumentation",action="store_true")
    ap.add_argument("--output",required=True); a=ap.parse_args(); raw=Path(a.raw); report={"runs":{},"ok":True}
    for mode in MODES:
        run=raw/f"{mode}_s42"; checks={}
        try:
            with (run/"summary.csv").open(newline="") as fp: summaries=list(csv.DictReader(fp))
            with (run/"minute.csv").open(newline="") as fp: minutes=list(csv.DictReader(fp))
            resource=json.loads((run/"resource.json").read_text()); row=summaries[0]; notes=row["notes"]
            repaired=note_int(notes,"repaired"); candidates=note_int(notes,"candidates")
            generated_ops=note_int(notes,"generated_ops"); completed_ops=note_int(notes,"completed_ops")
            dropped_ops=note_int(notes,"dropped_ops")
            achieved = sum(float(x["query_count"]) for x in minutes[:a.minutes]) / max(len(minutes[:a.minutes]), 1)
            checks={
              "one_summary":len(summaries)==1, "minute_rows":len(minutes)>=a.minutes,
              "resource_exit_zero":resource["returncode"]==0,
              "query_samples_present":all(float(x["query_count"])>0 for x in minutes[:a.minutes]),
              "no_failed_inserts":all(int(x["failed_inserts"])==0 for x in minutes),
              "no_deletes":all(int(x["total_deletes"])==0 for x in minutes),
              "mode_recorded":f"maintenance_mode={mode}" in notes,
              "precomputed_top10_recall_inputs":(
                  "gt_source=precomputed" in notes and note_int(notes,"gt_row_dim") >= 10
                  and note_int(notes,"recall_k") == 10) if a.require_instrumentation else True,
              "candidate_invariant":(candidates==0 if mode in ("off","trace") else candidates is not None and candidates>0),
              "repair_invariant":(repaired==0 if mode in ("off","trace","score") else repaired is not None and repaired>0),
              "budget_invariant":(float(row["maintenance_budget_core_s_per_s"])==0
                                  if mode in ("off","trace") or (mode=="score" and not a.require_instrumentation)
                                  else float(row["maintenance_budget_core_s_per_s"])>0),
            }; metrics={"mean_completed_searches_per_minute":achieved,"offered_attainment_pct":achieved/57000*100}
            if a.require_instrumentation:
                required_notes=("trace_queue_p50","trace_queue_p95","trace_queue_max","skipped_traces",
                                "repair_edges_added","lock_wait_p95_us","lock_wait_p99_us")
                checks["instrumentation_present"] = all(
                    note_float(notes,key) is not None for key in required_notes)
                checks["thread_cpu_budget_basis"] = "maintenance_timer=thread_cpu" in notes
                checks["total_operation_accounting"] = (
                    generated_ops is not None and completed_ops is not None and dropped_ops is not None
                    and generated_ops >= completed_ops
                    and dropped_ops == generated_ops - completed_ops)
                checks["minute_update_accounting"] = all(
                    int(x["total_inserts"]) == int(x["successful_inserts"]) + int(x["failed_inserts"])
                    and int(x["total_deletes"]) == int(x["successful_deletes"]) + int(x["failed_deletes"])
                    for x in minutes
                )
        except Exception as exc:
            checks={"complete":False,"error":str(exc)}; metrics={}
        ok=all(v for k,v in checks.items() if k!="error"); report["runs"][mode]={"ok":ok,"checks":checks}; report["ok"] &= ok
        report["runs"][mode]["metrics"]=metrics
    output=Path(a.output); output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2)); raise SystemExit(0 if report["ok"] else 1)

if __name__=="__main__": main()
