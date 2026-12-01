#!/usr/bin/env python3
"""Explicit binary-vector slicing, NPY concatenation, and exact GT generation.
Outputs are new files; no inferred dataset split, normalization, or graph state.
"""
import argparse,struct
from pathlib import Path
import numpy as np

def vectors(path):
    with path.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
    if path.stat().st_size!=8+4*n*d:raise ValueError(f'Invalid float32 fbin size: {path}')
    return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('slice');s.add_argument('--input',type=Path,required=True);s.add_argument('--start',type=int,required=True);s.add_argument('--count',type=int,required=True)
    n=sub.add_parser('concat-npy');n.add_argument('--inputs',type=Path,nargs='+',required=True)
    g=sub.add_parser('gt');g.add_argument('--base',type=Path,nargs='+',required=True);g.add_argument('--queries',type=Path,required=True);g.add_argument('--metric',choices=['ip','l2'],required=True);g.add_argument('--k',type=int,default=100);g.add_argument('--batch',type=int,default=256);g.add_argument('--threads',type=int,default=4)
    for parser in [s,n,g]:parser.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.cmd=='slice':
        v=vectors(a.input)
        if a.start<0 or a.count<=0 or a.start+a.count>len(v):raise ValueError('Invalid slice')
        with a.output.open('xb') as f:f.write(struct.pack('<II',a.count,v.shape[1]));v[a.start:a.start+a.count].tofile(f)
    elif a.cmd=='concat-npy':
        arrays=[np.load(x,mmap_mode='r',allow_pickle=False) for x in a.inputs]
        if not arrays or any(x.ndim!=2 or x.shape[1]!=arrays[0].shape[1] for x in arrays):raise ValueError('Dimensions differ')
        with a.output.open('xb') as f:
            f.write(struct.pack('<II',sum(len(x) for x in arrays),arrays[0].shape[1]))
            for x in arrays:
                for start in range(0,len(x),10000):np.asarray(x[start:start+10000],dtype='<f4').tofile(f)
    else:
        import faiss
        if min(a.k,a.batch,a.threads)<=0:raise ValueError('k, batch and threads must be positive')
        q=vectors(a.queries);faiss.omp_set_num_threads(a.threads)
        index=(faiss.IndexFlatIP if a.metric=='ip' else faiss.IndexFlatL2)(q.shape[1])
        for path in a.base:
            v=vectors(path)
            if v.shape[1]!=q.shape[1]:raise ValueError('Dimension mismatch')
            for start in range(0,len(v),10000):index.add(np.asarray(v[start:start+10000]))
        if index.ntotal<a.k:raise ValueError('k exceeds corpus size')
        with a.output.open('xb') as f:
            f.write(struct.pack('<II',len(q),a.k))
            for start in range(0,len(q),a.batch):
                _,ids=index.search(np.asarray(q[start:start+a.batch]),a.k)
                np.asarray(ids,dtype='<u4').tofile(f)
if __name__=='__main__':main()
