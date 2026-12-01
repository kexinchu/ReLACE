#!/usr/bin/env python3
"""Search processes finish before the separate offline evaluator sees labels."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
bench=root/'NGFix/build/test/bench_search_reuse'
base=root/'experiments/t2i10m_query_sets'
output=Path(__file__).resolve().parent/'formal'
sources=['NGFix/test/bench_search_reuse.cc','NGFix/ngfixlib/search/bounded_reuse.h',
         'NGFix/ngfixlib/graph/hnsw_ngfix.h','experiments/search_reuse_ablation/evaluate.py']
for name,group,seed_ef,repair_ef in [('hard_100_1500','hard',100,1500),
                                    ('hard_1000_2000','hard',1000,2000),
                                    ('easy_100_1500','easy',100,1500)]:
    out=output/name
    out.mkdir(parents=True,exist_ok=True)
    if (out/'measurements.csv').exists():
        raise RuntimeError(f'refusing to overwrite existing run: {out}')
    queries=base/f'queries/{group}_10k.fbin'
    command=['taskset','-c','40',str(bench),'--index',str(base/'index/base_after_insert.index'),
             '--queries',str(queries),'--out',str(out),'--count','1000','--rounds','3',
             '--seed-ef',str(seed_ef),'--repair-ef',str(repair_ef),'--max-ndc','100000','--rng-seed','42']
    manifest={'command':command,'start_unix':time.time(),'sources_sha256':{
        f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in sources},
        'binary_sha256':hashlib.sha256(bench.read_bytes()).hexdigest(),
        'queries_sha256':hashlib.sha256(queries.read_bytes()).hexdigest(),
        'index_stat':{'size':(base/'index/base_after_insert.index').stat().st_size,
                      'mtime_ns':(base/'index/base_after_insert.index').stat().st_mtime_ns},
        'scope':'unchanged 12M graph; first 1000 rows of each existing query cohort; repeated timings, not independent data seeds'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Starting',name,flush=True)
    with (out/'search.log').open('w') as log:
        subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    manifest['search_completed_unix']=time.time()
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with (out/'evaluation.log').open('w') as log:
        subprocess.run([sys.executable,str(output.parent/'evaluate.py'),'--run',str(out),
                        '--gt',str(base/f'queries/{group}_10k.gt.bin')],cwd=root,stdout=log,check=True)
    print('Completed',name,flush=True)
