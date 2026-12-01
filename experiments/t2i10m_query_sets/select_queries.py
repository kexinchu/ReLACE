#!/usr/bin/env python3
"""Four 10k training sets. Counts are 10x the Text2Image-1M run."""

import json
import os
from pathlib import Path
import struct

import faiss
import numpy as np
import pandas as pd

ROOT = str(Path(__file__).resolve().parents[2] / 'experiments/t2i10m_query_sets')
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "queries")
RANK_EF = 100
SELECT_N = 10_000
HARD_TEST_N = 100_000
TRAIN_OFFSET = 1_000_000


def load_fbin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("II", f.read(8))
    arr = np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(n, d))
    return np.ascontiguousarray(arr)


def load_ibin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("II", f.read(8))
    arr = np.memmap(path, dtype=np.int32, mode="r", offset=8, shape=(n, d))
    return np.ascontiguousarray(arr)


def write_fbin(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n, d = arr.shape
    with open(path, "wb") as f:
        f.write(struct.pack("II", n, d))
        arr.tofile(f)


def write_ibin(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    n, d = arr.shape
    with open(path, "wb") as f:
        f.write(struct.pack("II", n, d))
        arr.tofile(f)


def recall_at(path, efs):
    df = pd.read_csv(path, usecols=["query_id", "efs", "recall"])
    sub = df[df["efs"] == efs].sort_values("query_id")
    ids = sub["query_id"].to_numpy()
    if len(ids) == 0 or ids[0] != 0 or ids[-1] != len(ids) - 1 or not np.all(np.diff(ids) == 1):
        raise RuntimeError(f"{path} is not a dense query prefix at efs={efs}")
    return sub["recall"].to_numpy(dtype=np.float64)


def max_ip(references, queries):
    faiss.omp_set_num_threads(32)
    index = faiss.IndexFlatIP(references.shape[1])
    index.add(np.ascontiguousarray(references, dtype=np.float32))
    out = np.empty(queries.shape[0], dtype=np.float32)
    batch = 50_000
    for start in range(0, queries.shape[0], batch):
        end = min(start + batch, queries.shape[0])
        distances, _ = index.search(queries[start:end], 1)
        out[start:end] = distances[:, 0]
        print(f"max-ip {end}/{queries.shape[0]}", flush=True)
    return out


def top_indices(scores, n, largest):
    order = np.argsort(-scores if largest else scores, kind="mergesort")
    return order[:n]


def dump_set(name, indices, train, train_gt, recall, ip_test, ip_hard):
    indices = np.asarray(indices, dtype=np.int64)
    write_fbin(os.path.join(OUT, f"{name}_10k.fbin"), train[indices])
    write_ibin(os.path.join(OUT, f"{name}_10k.gt.bin"), train_gt[indices])
    meta = pd.DataFrame({
        "local_index": indices,
        "source_query_id": indices + TRAIN_OFFSET,
        "recall_ef100": recall[indices],
        "max_ip_to_test": ip_test[indices],
        "max_ip_to_hard100k": ip_hard[indices],
    })
    meta.to_csv(os.path.join(OUT, f"{name}_10k.csv"), index=False)
    print(f"{name}: recall mean={meta['recall_ef100'].mean():.4f} "
          f"min={meta['recall_ef100'].min():.4f} max={meta['recall_ef100'].max():.4f}", flush=True)
    return set(indices.tolist())


def main():
    os.makedirs(OUT, exist_ok=True)
    train_recall = recall_at(os.path.join(RES, "train_screen_perquery.csv"), RANK_EF)
    test_recall = recall_at(os.path.join(RES, "base_after_insert_perquery.csv"), RANK_EF)
    print("loading vectors", flush=True)
    train = load_fbin(os.path.join(DATA, "train_1M.fbin"))
    test = load_fbin(os.path.join(DATA, "test_1M.fbin"))
    train_gt = load_ibin(os.path.join(DATA, "train_1M.gt.bin"))
    if len(train_recall) != len(train) or len(test_recall) != len(test):
        raise RuntimeError("recall rows do not match query files")

    hard_test = top_indices(test_recall, HARD_TEST_N, largest=False)
    pd.DataFrame({
        "local_index": hard_test,
        "source_query_id": hard_test,
        "recall_ef100": test_recall[hard_test],
    }).to_csv(os.path.join(OUT, "test_hard_100k.csv"), index=False)

    print("nearest to test", flush=True)
    ip_test = max_ip(test, train)
    print("nearest to hard test", flush=True)
    ip_hard = max_ip(test[hard_test], train)

    chosen = {
        "easy": top_indices(train_recall, SELECT_N, largest=True),
        "hard": top_indices(train_recall, SELECT_N, largest=False),
        "closest": top_indices(ip_test, SELECT_N, largest=True),
        "hard_closest": top_indices(ip_hard, SELECT_N, largest=True),
    }
    sets = {name: dump_set(name, idx, train, train_gt, train_recall, ip_test, ip_hard)
            for name, idx in chosen.items()}
    names = list(sets)
    overlap = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap[f"{a}&{b}"] = len(sets[a] & sets[b])
    summary = {
        "rank_ef": RANK_EF,
        "select_n": SELECT_N,
        "hard_test_n": HARD_TEST_N,
        "train_recall_mean": float(train_recall.mean()),
        "test_recall_mean": float(test_recall.mean()),
        "train_recall_eq_1": int(np.sum(train_recall >= 1.0 - 1e-8)),
        "train_recall_eq_0": int(np.sum(train_recall <= 1e-8)),
        "overlap": overlap,
    }
    with open(os.path.join(OUT, "selection_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print("select_queries done", flush=True)


if __name__ == "__main__":
    main()
