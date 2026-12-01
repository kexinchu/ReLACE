#!/usr/bin/env python3
"""Small independent checks for binary slicing, concatenation, exact GT and overwrite refusal."""
from pathlib import Path
import struct,subprocess,sys,tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory() as d:
    p=Path(d);base=np.array([[0,1],[2,0],[1,3],[4,2]],dtype='<f4');queries=np.array([[1,.2],[.1,1]],dtype='<f4')
    def fbin(name,a):
        with (p/name).open('wb') as f:f.write(struct.pack('<II',*a.shape));a.tofile(f)
    def run(*args):subprocess.run([sys.executable,str(ROOT/'datasets/prepare.py'),*map(str,args)],check=True)
    def read(name):
        with (p/name).open('rb') as f:n,k=struct.unpack('<II',f.read(8));return np.fromfile(f,dtype='<f4').reshape(n,k)
    fbin('base',base);fbin('queries',queries)
    run('slice','--input',p/'base','--start',1,'--count',2,'--output',p/'slice')
    np.testing.assert_array_equal(read('slice'),base[1:3])
    np.save(p/'a.npy',base[:2]);np.save(p/'b.npy',base[2:])
    run('concat-npy','--inputs',p/'a.npy',p/'b.npy','--output',p/'concat')
    np.testing.assert_array_equal(read('concat'),base)
    for metric in ['ip','l2']:
        run('gt','--base',p/'base','--queries',p/'queries','--metric',metric,'--k',2,'--batch',1,'--output',p/metric)
        got=np.fromfile(p/metric,dtype='<u4',offset=8).reshape(2,2)
        scores=queries@base.T if metric=='ip' else -((queries[:,None]-base[None,:])**2).sum(axis=2)
        np.testing.assert_array_equal(got,np.argsort(-scores,axis=1)[:,:2])
    before=(p/'slice').read_bytes()
    r=subprocess.run([sys.executable,str(ROOT/'datasets/prepare.py'),'slice','--input',str(p/'base'),'--start','0','--count','1','--output',str(p/'slice')],capture_output=True)
    assert r.returncode!=0 and (p/'slice').read_bytes()==before
print('Data utility checks passed: slices, NPY order, IP/L2 GT, overwrite refusal')
