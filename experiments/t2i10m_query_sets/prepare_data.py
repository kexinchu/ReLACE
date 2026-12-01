#!/usr/bin/env python3
"""10x scale of the Text2Image-1M query-repair split.

base:   data/Text2Image10M/base.10M.fbin            (10,000,000, used in place)
insert: base.additional.10M.fbin[0:2_000_000]
test:   query.train.10M.fbin[0:1_000_000]
train:  query.train.10M.fbin[1_000_000:2_000_000]
"""

import json
import os
from pathlib import Path
import struct

SRC = str(Path(__file__).resolve().parents[2] / 'data/Text2Image10M')
DST = str(Path(__file__).resolve().parents[2] / 'experiments/t2i10m_query_sets/data')
INSERT_N = 2_000_000
QUERY_N = 1_000_000


def read_header(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("II", f.read(8))
    return n, d


def copy_range(src, dst, start, count):
    n, d = read_header(src)
    if start + count > n:
        raise RuntimeError(f"{src} has {n} vectors, cannot slice [{start}:{start + count}]")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    bytes_per = d * 4
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        fin.seek(8 + start * bytes_per)
        fout.write(struct.pack("II", count, d))
        remaining = count * bytes_per
        while remaining:
            chunk = fin.read(min(remaining, 64 * 1024 * 1024))
            if not chunk:
                raise RuntimeError(f"short read from {src}")
            fout.write(chunk)
            remaining -= len(chunk)
    print(f"wrote {dst} n={count} d={d}", flush=True)


def main():
    os.makedirs(DST, exist_ok=True)
    base_n, base_d = read_header(os.path.join(SRC, "base.10M.fbin"))
    if base_n < 10_000_000 or base_d != 200:
        raise RuntimeError(f"unexpected base header n={base_n} d={base_d}")
    insert = os.path.join(DST, "insert_2M.fbin")
    test = os.path.join(DST, "test_1M.fbin")
    train = os.path.join(DST, "train_1M.fbin")
    if not os.path.exists(insert):
        copy_range(os.path.join(SRC, "base.additional.10M.fbin"), insert, 0, INSERT_N)
    if not os.path.exists(test):
        copy_range(os.path.join(SRC, "query.train.10M.fbin"), test, 0, QUERY_N)
    if not os.path.exists(train):
        copy_range(os.path.join(SRC, "query.train.10M.fbin"), train, QUERY_N, QUERY_N)
    manifest = {
        "base": os.path.join(SRC, "base.10M.fbin"),
        "base_n": 10_000_000,
        "insert": insert,
        "insert_n": INSERT_N,
        "test": test,
        "train": train,
        "query_n": QUERY_N,
        "train_source_offset": QUERY_N,
        "repair_n": 10_000,
        "hard_test_n": 100_000,
    }
    with open(os.path.join(DST, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("prepare_data done", flush=True)


if __name__ == "__main__":
    main()
