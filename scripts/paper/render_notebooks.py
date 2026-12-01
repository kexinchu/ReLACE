#!/usr/bin/env python3
"""Execute trusted repository plotting cells from their data directory (no Jupyter needed)."""
import argparse,json,os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--group',required=True,choices=['Fig6-Dynamic','Fig10-Adaptive','Fig12-Scale-Write','Fig7-Static-QPS-Recall']);a=p.parse_args()
for book in sorted((ROOT/'Results'/a.group).rglob('*.ipynb')):
    os.chdir(book.parent)
    namespace={'__name__':'__main__','__file__':str(book)}
    for i,cell in enumerate(json.loads(book.read_text())['cells']):
        if cell['cell_type']=='code':exec(compile(''.join(cell['source']),f'{book.name}:cell{i}','exec'),namespace)
    print('Rendered',book.relative_to(ROOT))
