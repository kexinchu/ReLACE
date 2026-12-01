#!/usr/bin/env python3
"""Select repair queries by shortfall times workload demand.

Shortfall is 1 - Recall@10 of the training query at efSearch=100. Demand is
how many test queries fall near that training query. Nearness uses only
inner product, never the test query's recall or ground truth.

    score = shortfall * demand

The committed neighborhood is the 32 nearest training queries whose inner
product with the test query is at least 0.90. Other neighborhoods are
reported so the choice can be checked, and are not repaired unless named
with --commit.
"""

import argparse
import json
import os

import faiss
import numpy as np
import pandas as pd

from select_queries import (
    DATA,
    OUT,
    RES,
    TRAIN_OFFSET,
    load_fbin,
    load_ibin,
    recall_at,
    top_indices,
    write_fbin,
    write_ibin,
)

K_NEIGHBORS = 32
SELECT_N = 10_000
IP_THRESHOLDS = (0.85, 0.90, 0.93)
COMMITTED = "ip0.90_k32"
COUNTS_PATH = os.path.join(OUT, "train_demand_counts.npz")


def compute_counts():
    print("loading vectors", flush=True)
    train = load_fbin(os.path.join(DATA, "train_1M.fbin"))
    test = load_fbin(os.path.join(DATA, "test_1M.fbin"))
    n_train, dim = train.shape
    faiss.omp_set_num_threads(32)
    index = faiss.IndexFlatIP(dim)
    index.add(train)
    counts = {
        "k1": np.zeros(n_train, dtype=np.int32),
        "k10": np.zeros(n_train, dtype=np.int32),
        "k32": np.zeros(n_train, dtype=np.int32),
    }
    for threshold in IP_THRESHOLDS:
        counts[f"ip{threshold:.2f}_k32"] = np.zeros(n_train, dtype=np.int32)
    batch = 20_000
    for start in range(0, test.shape[0], batch):
        end = min(start + batch, test.shape[0])
        distances, ids = index.search(test[start:end], K_NEIGHBORS)
        if np.any(ids < 0):
            raise RuntimeError("faiss returned an empty neighbor")
        counts["k1"] += np.bincount(ids[:, :1].ravel(), minlength=n_train).astype(np.int32)
        counts["k10"] += np.bincount(ids[:, :10].ravel(), minlength=n_train).astype(np.int32)
        counts["k32"] += np.bincount(ids[:, :32].ravel(), minlength=n_train).astype(np.int32)
        for threshold in IP_THRESHOLDS:
            chosen = ids[distances >= threshold]
            counts[f"ip{threshold:.2f}_k32"] += np.bincount(chosen, minlength=n_train).astype(np.int32)
        print(f"demand {end}/{test.shape[0]}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(COUNTS_PATH, **counts)
    print(f"wrote {COUNTS_PATH}", flush=True)


def load_existing_sets():
    sets = {}
    for name in ("easy", "hard", "closest", "hard_closest"):
        frame = pd.read_csv(os.path.join(OUT, f"{name}_10k.csv"), usecols=["local_index"])
        sets[name] = set(frame["local_index"].astype(np.int64).tolist())
    return sets


def describe(name, indices, recall, demand, existing):
    indices = np.asarray(indices, dtype=np.int64)
    chosen = set(indices.tolist())
    row = {
        "variant": name,
        "recall_mean": float(recall[indices].mean()),
        "recall_p50": float(np.median(recall[indices])),
        "recall_eq_0": int(np.sum(recall[indices] <= 1e-8)),
        "recall_eq_1": int(np.sum(recall[indices] >= 1.0 - 1e-8)),
        "demand_mean": float(demand[indices].mean()),
        "demand_min": int(demand[indices].min()),
        "positive_demand_and_shortfall": int(np.sum((demand > 0) & (recall < 1.0 - 1e-8))),
    }
    for other, members in existing.items():
        row[f"overlap_{other}"] = len(chosen & members)
    return row


def variant_table(counts, recall, existing):
    shortfall = 1.0 - recall
    rows = []
    chosen = {}
    for name, demand in counts.items():
        demand = np.asarray(demand)
        score = shortfall * demand.astype(np.float64)
        indices = top_indices(score, SELECT_N, largest=True)
        if score[indices[-1]] <= 0:
            raise RuntimeError(f"{name} cannot fill {SELECT_N} queries with positive score")
        chosen[name] = indices
        rows.append(describe(name, indices, recall, demand, existing))
    return pd.DataFrame(rows), chosen


def commit(name, indices, recall, demand):
    train = load_fbin(os.path.join(DATA, "train_1M.fbin"))
    train_gt = load_ibin(os.path.join(DATA, "train_1M.gt.bin"))
    indices = np.asarray(indices, dtype=np.int64)
    stem = os.path.join(OUT, "demand_shortfall_10k")
    write_fbin(stem + ".fbin", train[indices])
    write_ibin(stem + ".gt.bin", train_gt[indices])
    pd.DataFrame({
        "local_index": indices,
        "source_query_id": indices + TRAIN_OFFSET,
        "recall_ef100": recall[indices],
        "demand": demand[indices],
        "shortfall": 1.0 - recall[indices],
        "score": (1.0 - recall[indices]) * demand[indices],
    }).to_csv(stem + ".csv", index=False)
    summary = {
        "metric": "shortfall_times_demand",
        "variant": name,
        "definition": (
            "demand counts test queries that list this training query among their "
            "32 nearest training queries at inner product >= 0.90; "
            "shortfall is 1 - Recall@10 at efSearch=100; test recall is not used"
        ),
        "k_neighbors": K_NEIGHBORS,
        "ip_threshold": 0.90,
        "select_n": SELECT_N,
        "recall_mean": float(recall[indices].mean()),
        "demand_mean": float(np.asarray(demand)[indices].mean()),
    }
    with open(os.path.join(OUT, "demand_shortfall_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {stem}.fbin", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute", action="store_true", help="run the neighborhood pass")
    parser.add_argument("--commit", default="", help="write this variant as demand_shortfall_10k")
    args = parser.parse_args()
    if args.compute or not os.path.exists(COUNTS_PATH):
        compute_counts()
    stored = np.load(COUNTS_PATH)
    counts = {key: stored[key] for key in stored.files}
    recall = recall_at(os.path.join(RES, "train_screen_perquery.csv"), 100)
    if len(recall) != len(next(iter(counts.values()))):
        raise RuntimeError("train recall rows do not match demand counts")
    table, chosen = variant_table(counts, recall, load_existing_sets())
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False), flush=True)
    table.to_csv(os.path.join(OUT, "demand_shortfall_variants.csv"), index=False)
    name = args.commit or COMMITTED
    if name not in chosen:
        raise RuntimeError(f"unknown variant {name}; choices: {', '.join(chosen)}")
    commit(name, chosen[name], recall, counts[name])


if __name__ == "__main__":
    main()
