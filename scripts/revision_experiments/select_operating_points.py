#!/usr/bin/env python3
"""Select and tabulate the three predeclared Experiment 2 comparisons."""

import argparse, csv
from itertools import product
from pathlib import Path

import pandas as pd

METHODS = ("ReLACE", "NGFix")

def closest_pair(a, b, column, tolerance=.05):
    pairs=[]
    for (_,x),(_,y) in product(a.iterrows(),b.iterrows()):
        denom=max(abs(float(x[column])),abs(float(y[column])),1e-12)
        gap=abs(float(x[column])-float(y[column]))/denom
        pairs.append((gap,-min(float(x.mean_recall_at_10),float(y.mean_recall_at_10)),x,y))
    gap,_,x,y=min(pairs,key=lambda p:(p[0],p[1]))
    return x,y,gap,gap<=tolerance

def selected_rows(frame):
    output=[]
    for dataset,ds in frame.groupby("dataset",sort=False):
        groups={m:ds[ds.method==m] for m in METHODS}
        if any(g.empty for g in groups.values()): raise ValueError(f"{dataset}: both methods required")
        for label,column in [("equal_maintenance_budget","maintenance_budget_core_s_per_s"),("equal_p99_bound","p99_latency_ms")]:
            x,y,gap,matched=closest_pair(groups[METHODS[0]],groups[METHODS[1]],column)
            for row in (x,y):
                item=row.to_dict(); item.update(operating_point=label,matched=matched,relative_gap=gap); output.append(item)
        for method in METHODS:
            row=groups[method].sort_values(["maintenance_budget_core_s_per_s","p99_latency_ms"]).iloc[0]
            item=row.to_dict(); item.update(operating_point="lowest_budget",matched=True,relative_gap=0.0); output.append(item)
    return output

def latex(rows):
    lines=[r"\begin{tabular}{lllrrrr}",r"\toprule",r"Dataset & Point & Method & Recall@10 & P95 (ms) & P99 (ms) & Budget \\",r"\midrule"]
    for r in rows:
        lines.append(f"{r['dataset']} & {r['operating_point'].replace('_',' ')} & {r['method']} & {float(r['mean_recall_at_10']):.4f} & {float(r['p95_latency_ms']):.2f} & {float(r['p99_latency_ms']):.2f} & {float(r['maintenance_budget_core_s_per_s']):.3f} " + r"\\")
    return "\n".join(lines+[r"\bottomrule",r"\end{tabular}"])+"\n"

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--out-dir",required=True); a=ap.parse_args()
    frame=pd.read_csv(a.input); required={"dataset","method","config_id","mean_recall_at_10","p95_latency_ms","p99_latency_ms","maintenance_budget_core_s_per_s"}
    missing=required-set(frame.columns)
    if missing: raise ValueError(f"missing columns: {sorted(missing)}")
    rows=selected_rows(frame); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    fields=list(rows[0]);
    with (out/"operating_points.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=fields); w.writeheader(); w.writerows(rows)
    (out/"operating_points.tex").write_text(latex(rows))

if __name__=="__main__": main()
