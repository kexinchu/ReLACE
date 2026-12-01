#!/usr/bin/env python3
"""Reaggregate recorded per-query timing/recall; no claim of independently recomputed GT."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[2]/'artifact/measurements/search_reuse'
for run in sorted(root.iterdir()):
    frame=pd.read_csv(run/'evaluated.csv');summary=json.loads((run/'summary.json').read_text())
    for method,g in frame.groupby('method'):
        recorded=summary[method];ms=g.latency_us.to_numpy()/1000
        actual={'mean_ms':ms.mean(),'p99_ms':np.quantile(ms,.99),'ndc':g.ndc.mean(),'recall100':g.recall100.mean()}
        for key,value in actual.items():
            if not np.isclose(value,recorded[key],rtol=1e-10,atol=1e-10):raise ValueError((run.name,method,key,value,recorded[key]))
    fresh=summary['fresh'];continued=summary['continue']
    print(run.name,'verified; continuation time saving %.3f%%; NDC saving %.3f%%' % ((1-continued['mean_ms']/fresh['mean_ms'])*100,(1-continued['ndc']/fresh['ndc'])*100))
