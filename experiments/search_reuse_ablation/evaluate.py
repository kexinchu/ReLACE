#!/usr/bin/env python3
"""Offline-only labels: run AFTER bench_search_reuse exits. Never fed to search."""
import argparse,csv,json,struct,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--gt',type=Path,required=True);a=p.parse_args()
with a.gt.open('rb') as f:n,k=struct.unpack('<II',f.read(8))
truth=np.memmap(a.gt,dtype='<i4',mode='r',offset=8,shape=(n,k))
sets={}
with (a.run/'neighbors.csv').open() as f:
 for x in csv.DictReader(f):sets.setdefault((int(x['round']),int(x['query']),x['method']),[]).append(int(x['id']))
rows=list(csv.DictReader((a.run/'measurements.csv').open()))
for row in rows:
 key=(int(row['round']),int(row['query']),row['method']);got=sets[key]
 assert len(got)==len(set(got))==100,key
 row['recall100']=len(set(got)&set(truth[key[1],:100]))/100
 # Paired repetitions must yield identical IDs; timing repetitions are not data seeds.
 assert got==sets[(0,key[1],key[2])],key
summary={}
for method in sorted({r['method'] for r in rows}):
 selected=[x for x in rows if x['method']==method]
 v=np.array([float(x['latency_us'])/1000 for x in selected])
 summary[method]={'queries':len({x['query'] for x in selected}),'rounds':len({x['round'] for x in selected}),
  'mean_ms':float(v.mean()),'p50_ms':float(np.quantile(v,.5)),'p95_ms':float(np.quantile(v,.95)),'p99_ms':float(np.quantile(v,.99)),
  'ndc':float(np.mean([int(x['ndc']) for x in selected])),
  'recall100':float(np.mean([x['recall100'] for x in selected])),
  'payload_bytes':float(np.mean([int(x['snapshot_bytes']) for x in selected])),
  'cap_hits':sum(int(x['budget_exhausted']) for x in selected)}
summary['provenance']={'gt_used_only_offline':str(a.gt),'neighbors_sha256':hashlib.sha256((a.run/'neighbors.csv').read_bytes()).hexdigest(),
 'capture_minus_serving_mean_ms':summary['capture']['mean_ms']-summary['serving']['mean_ms'],
 'capture_minus_native_serving_mean_ms':summary['capture']['mean_ms']-summary['native_serving']['mean_ms'],
 'evaluator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'percentiles':'pooled query latency across repeated timing rounds; no claim of independent data seeds'}
queries=sorted({int(x['query']) for x in rows})
summary['paired_comparisons']={
 name:float(np.mean([set(sets[(0,q,left)])==set(sets[(0,q,right)]) for q in queries]))
 for name,left,right in [('seed_matches_fresh','seed','fresh'),
                         ('continue_matches_fresh','continue','fresh'),
                         ('native_serving_matches_capture','native_serving','capture')]}
(a.run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (a.run/'evaluated.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(summary,indent=2))
