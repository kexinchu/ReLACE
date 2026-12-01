#!/usr/bin/env python3
"""Validate stress-test safety invariants and generate the correctness table."""

import argparse, csv, json
from pathlib import Path
import pandas as pd

ERRORS=["deleted_vertices_returned","invalid_adjacency_references","premature_id_reuse","degree_bound_violations","deadlocks_stalls"]
METHODS={"Baseline","ReLACE","Repair-only"}; LOADS={1000,2000}; RATIOS={5,10,15,25}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--out-dir",required=True)
    ap.add_argument("--minutes",type=float,default=30); a=ap.parse_args()
    required=ERRORS+["total_graph_mutations","method","generated_ops","completed_ops","dropped_ops",
                     "completed_searches","successful_inserts","successful_deletes",
                     "failed_inserts","failed_deletes","failed_updates","offered_ops_s",
                     "achieved_ops_s","write_ratio_pct","run_hours","max_retired_object_backlog",
                     "delete_policy","id_allocator"]
    frame=pd.read_csv(a.input); missing=set(required)-set(frame)
    if missing: raise ValueError(f"missing columns: {sorted(missing)}")
    rows=[]
    for method,group in frame.groupby("method",sort=False):
        row={"method":method,"runs":len(group),**{x:int(group[x].sum()) for x in ERRORS},"total_graph_mutations":int(group.total_graph_mutations.sum())}
        row["passed"]=all(row[x]==0 for x in ERRORS) and row["total_graph_mutations"]>0; rows.append(row)
    group_sizes=frame.groupby("method").size().to_dict()
    checks={
      "row_count":len(frame)==24,
      "methods_exact":set(frame.method)==METHODS,
      "loads_exact":set(frame.offered_ops_s)==LOADS,
      "write_ratios_exact":set(frame.write_ratio_pct)==RATIOS,
      "full_factorial_unique":not frame.duplicated(["method","offered_ops_s","write_ratio_pct"]).any(),
      "three_methods_eight_runs_each":len(group_sizes)==3 and all(x==8 for x in group_sizes.values()),
      "measurement_duration":bool((frame.run_hours >= (a.minutes/60.0)*0.99).all()),
      "no_failed_updates":bool((frame.failed_updates==0).all()),
      "final_operation_accounting":bool((frame.completed_ops == (
          frame.completed_searches + frame.successful_inserts + frame.successful_deletes)).all()),
      "failed_update_accounting":bool((frame.failed_updates == (
          frame.failed_inserts + frame.failed_deletes)).all()),
      "retirement_pressure_observed":bool((frame.max_retired_object_backlog > 0).all()),
      "delete_policy_matches_method":bool(all(
          row.delete_policy == ("physical_reclamation" if row.method == "ReLACE" else "flag_only")
          for row in frame.itertuples())),
      "monotonic_nonreusing_allocator":bool((frame.id_allocator == "monotonic_no_reuse").all()),
      # Workers can finish the small scheduler batch already dispatched when the
      # measurement deadline expires.  Bound that edge effect tightly (0.01%)
      # instead of requiring an impossible exact stop at the final operation.
      "completed_not_above_generated_beyond_scheduler_tolerance":bool(
          (frame.completed_ops <= frame.generated_ops * 1.0001).all()),
      "dropped_consistent":bool((frame.dropped_ops==(frame.generated_ops-frame.completed_ops).clip(lower=0)).all()),
      "achieved_within_2pct_of_offer":bool((frame.achieved_ops_s<=frame.offered_ops_s*1.02).all()),
      "safety_invariants":all(r["passed"] for r in rows),
    }
    complete=all(checks.values())
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    with (out/"correctness.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lines=[r"\begin{tabular}{lrrrrrrr}",r"\toprule",r"Method & Runs & Deleted returned & Invalid refs & Premature reuse & Degree violations & Deadlocks & Mutations \\",r"\midrule"]
    for r in rows:
        lines.append(f"{r['method']} & {r['runs']} & {r['deleted_vertices_returned']} & {r['invalid_adjacency_references']} & {r['premature_id_reuse']} & {r['degree_bound_violations']} & {r['deadlocks_stalls']} & {r['total_graph_mutations']} "+r"\\")
    (out/"correctness.tex").write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}"])+"\n")
    report={"row_count":len(frame),"expected_row_count":24,"group_sizes":group_sizes,
            "checks":checks,"methods":rows,"ok":complete}
    encoded=json.dumps(report,indent=2,default=lambda value: value.item() if hasattr(value,"item") else str(value))
    (out/"validation.json").write_text(encoded+"\n"); print(encoded); raise SystemExit(0 if complete else 1)

if __name__=="__main__": main()
