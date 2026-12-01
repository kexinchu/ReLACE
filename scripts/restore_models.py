#!/usr/bin/env python3
"""Restore the exact published LightGBM text models, verifying compressed and raw SHA-256."""
import hashlib,json,lzma,os,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1048576):h.update(chunk)
    return h.hexdigest()
def main():
    for item in json.loads((ROOT/'artifact/models/manifest.json').read_text()):
        dst=ROOT/item['path']
        if dst.exists():
            if digest(dst)!=item['sha256']:raise FileExistsError(f'Refusing to replace different model: {dst}')
            print('Verified existing',item['path']);continue
        dst.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(dir=dst.parent,prefix='.restore-')
        try:
            with os.fdopen(fd,'wb') as out, tempfile.TemporaryFile() as archive:
                h=hashlib.sha256()
                for part in item['archive_parts']:
                    with (ROOT/part).open('rb') as src:
                        while chunk:=src.read(1048576):h.update(chunk);archive.write(chunk)
                if h.hexdigest()!=item['archive_sha256']:raise ValueError('Archive checksum mismatch')
                archive.seek(0)
                with lzma.LZMAFile(archive,'rb') as f:
                    while chunk:=f.read(1048576):out.write(chunk)
            if Path(tmp).stat().st_size!=item['bytes'] or digest(Path(tmp))!=item['sha256']:raise ValueError('Restored model mismatch')
            os.link(tmp,dst) # Atomic create, without overwriting a concurrently created file.
        finally:Path(tmp).unlink(missing_ok=True)
        print('Restored',item['path'])
if __name__=='__main__':main()
