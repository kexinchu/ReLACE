#!/usr/bin/env python3
"""Validate local inputs against a sampled fingerprint manifest; no full-hash claim."""
import argparse,hashlib,json,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def fingerprint(p):
    n=p.stat().st_size;h=hashlib.sha256();h.update(str(n).encode())
    with p.open('rb') as f:
        h.update(f.read(1048576))
        if n>1048576:f.seek(max(0,n-1048576));h.update(f.read(1048576))
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('inputs.json'));a=p.parse_args();failed=0
    for item in json.loads(a.manifest.read_text())['inputs']:
        f=a.root/item['path'];ok=f.is_file() and f.stat().st_size==item['bytes'] and fingerprint(f)==item['sampled_sha256']
        print('OK' if ok else 'MISSING/MISMATCH',item['path']);failed+=not ok
    raise SystemExit(1 if failed else 0)
if __name__=='__main__':main()
