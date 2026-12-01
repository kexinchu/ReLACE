#!/usr/bin/env python3
"""Exact top-100 inner-product ground truth on the 12M post-insert corpus."""

import os
from pathlib import Path
import struct

import faiss
import numpy as np

ROOT = str(Path(__file__).resolve().parents[2] / 'experiments/t2i10m_query_sets')
DATA = os.path.join(ROOT, "data")
BASE = str(Path(__file__).resolve().parents[2] / 'data/Text2Image10M/base.10M.fbin')
K = 100
BATCH = 20_000
THREADS = 32


def load_fbin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("II", f.read(8))
    arr = np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(n, d))
    print(f"copy {path} {n}x{d}", flush=True)
    return np.ascontiguousarray(arr)


def expected_bytes(n):
    return 8 + n * K * 4


def build_index():
    faiss.omp_set_num_threads(THREADS)
    base = load_fbin(BASE)
    index = faiss.IndexFlatIP(base.shape[1])
    print(f"add base {base.shape}", flush=True)
    index.add(base)
    del base
    ins = load_fbin(os.path.join(DATA, "insert_2M.fbin"))
    print(f"add insert {ins.shape}", flush=True)
    index.add(ins)
    del ins
    if index.ntotal != 12_000_000:
        raise RuntimeError(f"corpus size {index.ntotal}")
    print(f"index ntotal={index.ntotal}", flush=True)
    return index


def write_gt(index, query_path, out_path):
    queries = load_fbin(query_path)
    n, d = queries.shape
    if os.path.exists(out_path) and os.path.getsize(out_path) == expected_bytes(n):
        print(f"skip complete {out_path}", flush=True)
        return
    if os.path.exists(out_path):
        os.remove(out_path)
    with open(out_path, "wb") as f:
        f.write(struct.pack("II", n, K))
        for start in range(0, n, BATCH):
            end = min(start + BATCH, n)
            distances, ids = index.search(queries[start:end], K)
            if ids.min() < 0 or ids.max() >= index.ntotal:
                raise RuntimeError("ground-truth id out of range")
            if start == 0:
                manual = None
                # Recompute against the index by a direct reconstruct of the top ids.
                # IndexFlatIP stores the original vectors in insertion order.
                top = ids[0, :5]
                vecs = np.vstack([index.reconstruct(int(i)) for i in top])
                manual = vecs @ queries[0]
                if not np.allclose(manual, distances[0, :5], rtol=1e-4, atol=1e-4):
                    raise RuntimeError(f"faiss IP mismatch {manual} vs {distances[0, :5]}")
            ids.astype(np.int32).tofile(f)
            f.flush()
            print(f"{os.path.basename(out_path)} {end}/{n}", flush=True)
    if os.path.getsize(out_path) != expected_bytes(n):
        raise RuntimeError(f"short ground-truth file {out_path}")
    print(f"wrote {out_path}", flush=True)


def main():
    index = build_index()
    write_gt(index, os.path.join(DATA, "test_1M.fbin"), os.path.join(DATA, "test_1M.gt.bin"))
    write_gt(index, os.path.join(DATA, "train_1M.fbin"), os.path.join(DATA, "train_1M.gt.bin"))
    print("compute_gt done", flush=True)


if __name__ == "__main__":
    main()
