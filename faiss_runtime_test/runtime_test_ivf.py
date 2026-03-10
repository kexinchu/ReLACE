"""
FAISS IVF Runtime Test — mirrors the structure of runtime_test.py (HNSW).

Workload (same rates as main.cc / HNSW test):
  Search : 1000 QPS total (8 threads × 125 QPS)
  Insert : 126  QPS total (distributed across 8 threads)
  Delete : 14   QPS total (9:1 ratio with insert)

Index: IndexIVFFlat (inner-product or L2)
  - Must train() before add(); training uses a sample of base data.
  - add()       is NOT thread-safe → protected by a global insert mutex
  - remove_ids() IS supported → real delete (no soft-delete)

Per-minute CSV columns (matching main.cc / HNSW output):
  timestamp, minute, query_count, qps, avg_recall, avg_ndc,
  avg_latency_ms, p95_latency_ms, p99_latency_ms,
  total_searches, total_inserts, successful_inserts,
  total_deletes, successful_deletes, index_size
"""

import argparse
import csv
import os
import struct
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
import faiss

# ─── CLI ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="FAISS IVF 300-min runtime test")
    p.add_argument("--base_data_path",         required=True)
    p.add_argument("--additional_vector_path",  required=True)
    p.add_argument("--query_path",              required=True)
    p.add_argument("--gt_path",                 required=True)
    p.add_argument("--faiss_index_path",        default="",
                   help="Pre-built FAISS index to load (skips build if provided)")
    p.add_argument("--metric",    default="ip",   choices=["ip", "l2"])
    p.add_argument("--nlist",    type=int, default=4096,
                   help="Number of IVF clusters (e.g. 4*sqrt(n))")
    p.add_argument("--nprobe",   type=int, default=128,
                   help="Number of clusters to search at query time")
    p.add_argument("--train_sample_size", type=int, default=0,
                   help="Max vectors for training (0 = use min(256000, n_base))")
    p.add_argument("--K",         type=int, default=100)
    p.add_argument("--search_qps_total",  type=float, default=1000.0)
    p.add_argument("--insert_qps_total",  type=float, default=126.0)
    p.add_argument("--delete_qps_total",  type=float, default=14.0)
    p.add_argument("--num_search_threads",type=int,   default=8)
    p.add_argument("--duration_minutes",  type=int,   default=300)
    p.add_argument("--warmup_seconds",    type=int,   default=60)
    p.add_argument("--result_dir",        default="./results")
    p.add_argument("--result_file",       default="runtime_faiss_ivf_results.csv")
    return p.parse_args()


# ─── Binary file helpers ───────────────────────────────────────────────────────
def load_fbin(path, dtype=np.float32):
    """Load .fbin format: [n:uint32][d:uint32][n*d floats]"""
    with open(path, "rb") as f:
        n, d = struct.unpack("II", f.read(8))
        data = np.frombuffer(f.read(n * d * 4), dtype=dtype).reshape(n, d)
    print(f"  Loaded {n:,} × {d} from {path}")
    return data


def load_gt_ids(path):
    """Load ground-truth file with only IDs: [n:uint32][d:uint32][n*d uint32]"""
    with open(path, "rb") as f:
        n, d = struct.unpack("II", f.read(8))
        ids = np.frombuffer(f.read(n * d * 4), dtype=np.uint32).reshape(n, d)
    print(f"  Loaded GT {n:,} × {d} from {path}")
    return ids


# ─── Recall ───────────────────────────────────────────────────────────────────
def compute_recall(result_ids, gt_row, k, deleted_ids_set=None):
    """Recall@k against gt_row. For IVF, deleted_ids_set is unused (real delete)."""
    gt_k = gt_row[:k]
    if deleted_ids_set:
        gt_k = [g for g in gt_k if g not in deleted_ids_set]
    if len(gt_k) == 0:
        return 1.0
    hits = sum(1 for r in result_ids if r in set(gt_k))
    return hits / len(gt_k)


# ─── Shared state ─────────────────────────────────────────────────────────────
class SharedState:
    def __init__(self, index, faiss_metric, nprobe):
        self.index        = index
        self.faiss_metric = faiss_metric
        self.nprobe       = nprobe

        self.total_searches     = 0
        self.total_inserts      = 0
        self.successful_inserts = 0
        self.failed_inserts     = 0
        self.total_deletes      = 0
        self.successful_deletes = 0
        self.failed_deletes     = 0

        self.counters_lock = threading.Lock()
        self.insert_lock   = threading.Lock()

        # IVF supports remove_ids: store FAISS ids of inserted vectors for real delete
        self.inserted_faiss_ids_deque = deque()
        self.inserted_ids_lock        = threading.Lock()

        self.results_buffer = []
        self.results_lock   = threading.Lock()
        self.next_insert_id = 0
        self.insert_id_lock = threading.Lock()
        self.stop = False

    def bump(self, **kwargs):
        with self.counters_lock:
            for k, v in kwargs.items():
                setattr(self, k, getattr(self, k) + v)

    def next_id(self):
        with self.insert_id_lock:
            nid = self.next_insert_id
            self.next_insert_id += 1
            return nid


# ─── Search thread ─────────────────────────────────────────────────────────────
def test_thread(ss: SharedState,
                queries: np.ndarray,
                gt_ids: np.ndarray,
                additional: np.ndarray,
                k: int,
                thread_id: int,
                num_threads: int,
                search_qps_per_thread: float,
                insert_qps_per_thread: float,
                delete_qps_per_thread: float):

    search_interval = 1.0 / search_qps_per_thread
    insert_interval = 1.0 / insert_qps_per_thread
    delete_interval = 1.0 / delete_qps_per_thread

    q_pts, _ = queries.shape
    add_num = len(additional)

    rng = np.random.default_rng(thread_id * 0x9e3779b9 + int(time.time() * 1e6))

    last_search = time.perf_counter()
    last_insert = time.perf_counter()
    last_delete = time.perf_counter()
    insert_count_since_last_delete = 0

    while not ss.stop:
        now = time.perf_counter()

        # ── Search ──────────────────────────────────────────────────────────
        if now - last_search >= search_interval:
            q_idx = int(rng.integers(0, q_pts))
            qv = queries[q_idx:q_idx+1]

            t0 = time.perf_counter()
            D, I = ss.index.search(qv, k)
            t1 = time.perf_counter()

            lat_ms  = (t1 - t0) * 1000.0
            res_ids = I[0]
            ndc     = k

            gt_row = gt_ids[q_idx]
            recall = compute_recall(res_ids, gt_row, k)

            with ss.results_lock:
                ss.results_buffer.append((recall, ndc, lat_ms))

            ss.bump(total_searches=1)
            last_search += search_interval
            if last_search < now - search_interval:
                last_search = now

        # ── Insert ──────────────────────────────────────────────────────────
        if now - last_insert >= insert_interval:
            _ = ss.next_id()
            vec_idx = int(rng.integers(0, add_num))
            vec = additional[vec_idx:vec_idx+1].copy()

            try:
                with ss.insert_lock:
                    ss.index.add(vec)
                    faiss_id = ss.index.ntotal - 1
                with ss.inserted_ids_lock:
                    ss.inserted_faiss_ids_deque.append(faiss_id)
                ss.bump(total_inserts=1, successful_inserts=1)
                insert_count_since_last_delete += 1
            except Exception:
                ss.bump(total_inserts=1, failed_inserts=1)

            last_insert += insert_interval
            if last_insert < now - insert_interval:
                last_insert = now

        # ── Delete (real remove_ids) ────────────────────────────────────────
        should_delete = (insert_count_since_last_delete >= 9) or \
                        (now - last_delete >= delete_interval and
                         insert_count_since_last_delete > 0)

        if should_delete:
            faiss_id_to_remove = None
            with ss.inserted_ids_lock:
                if ss.inserted_faiss_ids_deque:
                    faiss_id_to_remove = ss.inserted_faiss_ids_deque.popleft()

            if faiss_id_to_remove is not None:
                try:
                    with ss.insert_lock:
                        ids_to_remove = np.array([faiss_id_to_remove], dtype=np.int64)
                        ss.index.remove_ids(ids_to_remove)
                    ss.bump(total_deletes=1, successful_deletes=1)
                    insert_count_since_last_delete = 0
                except Exception:
                    ss.bump(total_deletes=1, failed_deletes=1)

                last_delete += delete_interval
                if last_delete < now - delete_interval:
                    last_delete = now

        time.sleep(0.0001)


# ─── Statistics thread ─────────────────────────────────────────────────────────
def statistics_thread(ss: SharedState, result_path: str):
    minute_count = 0

    header = [
        "timestamp", "minute", "query_count", "qps",
        "avg_recall", "avg_ndc", "avg_latency_ms",
        "p95_latency_ms", "p99_latency_ms",
        "total_searches", "total_inserts", "successful_inserts",
        "total_deletes", "successful_deletes", "index_size"
    ]

    with open(result_path, "w", newline="") as f:
        csv.writer(f).writerow(header)

    while not ss.stop:
        for _ in range(60):
            time.sleep(1)
            if ss.stop:
                break

        minute_count += 1

        with ss.results_lock:
            cur, ss.results_buffer = ss.results_buffer, []

        if not cur:
            print(f"\n[Minute {minute_count}] No queries recorded.")
            continue

        recalls   = [r[0] for r in cur]
        ndcs      = [r[1] for r in cur]
        latencies = sorted(r[2] for r in cur)
        n = len(cur)

        avg_recall = sum(recalls)   / n
        avg_ndc    = sum(ndcs)      / n
        avg_lat    = sum(latencies) / n
        qps_actual = n / 60.0
        p95 = latencies[int((n - 1) * 0.95)]
        p99 = latencies[int((n - 1) * 0.99)]

        with ss.counters_lock:
            ts = ss.total_searches
            ti = ss.total_inserts
            si = ss.successful_inserts
            td = ss.total_deletes
            sd = ss.successful_deletes
        with ss.insert_lock:
            idx_size = ss.index.ntotal

        print(
            f"\n=== Minute {minute_count} ===\n"
            f"  Queries  : {n:,}  QPS: {qps_actual:.1f}\n"
            f"  Recall   : {avg_recall:.4f}\n"
            f"  NDC(avg) : {avg_ndc:.1f}\n"
            f"  Latency  : mean={avg_lat:.2f} ms  p95={p95:.2f} ms  p99={p99:.2f} ms\n"
            f"  Inserts  : {ti:,} attempted / {si:,} success\n"
            f"  Deletes  : {td:,} attempted / {sd:,} success (real remove_ids)\n"
            f"  Index size (ntotal): {idx_size:,}"
        )

        row = [
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            minute_count, n, f"{qps_actual:.4f}",
            f"{avg_recall:.4f}", f"{avg_ndc:.2f}", f"{avg_lat:.2f}",
            f"{p95:.2f}", f"{p99:.2f}",
            ts, ti, si, td, sd, idx_size
        ]
        with open(result_path, "a", newline="") as f:
            csv.writer(f).writerow(row)


# ─── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    os.makedirs(args.result_dir, exist_ok=True)
    result_path = os.path.join(args.result_dir, args.result_file)

    faiss_metric = faiss.METRIC_INNER_PRODUCT if args.metric == "ip" else faiss.METRIC_L2

    # ── Load data ──────────────────────────────────────────────────────────────
    print("\n=== Loading Data ===")
    base_data   = load_fbin(args.base_data_path)
    additional  = load_fbin(args.additional_vector_path)
    queries     = load_fbin(args.query_path)
    gt_ids      = load_gt_ids(args.gt_path)
    n_base, dim = base_data.shape

    n_q = min(len(queries), len(gt_ids))
    queries = queries[:n_q]
    gt_ids  = gt_ids[:n_q]
    print(f"  Using {n_q:,} queries (matched with GT)")

    if args.metric == "ip":
        print("  Normalising vectors for inner-product search (unit vectors)")
        faiss.normalize_L2(base_data)
        faiss.normalize_L2(additional)
        faiss.normalize_L2(queries)

    # ── Build or load FAISS IVF index ─────────────────────────────────────────
    print("\n=== FAISS Index (IVF) ===")
    if args.faiss_index_path and os.path.exists(args.faiss_index_path):
        print(f"  Loading pre-built index: {args.faiss_index_path}")
        index = faiss.read_index(args.faiss_index_path)
        if not isinstance(index, faiss.IndexIVFFlat):
            raise SystemExit("  Error: Loaded index is not IndexIVFFlat.")
        index.nprobe = args.nprobe
        print(f"  Loaded. ntotal={index.ntotal:,}  nprobe={args.nprobe}")
    else:
        nlist = args.nlist
        train_size = args.train_sample_size or min(256_000, n_base)
        train_size = min(train_size, n_base)
        if train_size < 30 * nlist:
            train_size = min(30 * nlist, n_base)
            print(f"  Adjusted train_sample_size to {train_size:,} (>= 30*nlist)")

        print(f"  Building IndexIVFFlat nlist={nlist} nprobe={args.nprobe} ...")
        faiss.omp_set_num_threads(os.cpu_count())

        quantizer = faiss.IndexFlatIP(dim) if args.metric == "ip" else faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss_metric)

        training_vectors = base_data[:train_size].astype(np.float32)
        print(f"  Training on {len(training_vectors):,} vectors ...")
        t0 = time.time()
        index.train(training_vectors)
        print(f"  Train done in {time.time()-t0:.1f}s")

        t0 = time.time()
        batch = 500_000
        for start in range(0, n_base, batch):
            end = min(start + batch, n_base)
            index.add(base_data[start:end])
            print(f"  Added {end:,}/{n_base:,} vectors ({time.time()-t0:.0f}s)")
        print(f"  Build done in {time.time()-t0:.1f}s. ntotal={index.ntotal:,}")

        index.nprobe = args.nprobe

        save_path = os.path.join(args.result_dir, "faiss_ivf.index")
        faiss.write_index(index, save_path)
        print(f"  Index saved to {save_path}")

    # ── Warm-up ────────────────────────────────────────────────────────────────
    print(f"\n=== Warm-up ({args.warmup_seconds}s) ===")
    t0 = time.time()
    wi = 0
    while time.time() - t0 < args.warmup_seconds:
        qv = queries[wi % n_q:wi % n_q + 1]
        index.search(qv, args.K)
        wi += 1
    print(f"  Warm-up done ({wi:,} queries).")

    # ── Shared state ───────────────────────────────────────────────────────────
    ss = SharedState(index, faiss_metric, args.nprobe)
    ss.next_insert_id = n_base

    # ── Print config ───────────────────────────────────────────────────────────
    nt = args.num_search_threads
    print(f"\n=== Runtime Test Configuration ===")
    print(f"  Index type     : IndexIVFFlat  nlist={args.nlist}  nprobe={args.nprobe}")
    print(f"  Base vectors   : {n_base:,}  dim={dim}")
    print(f"  Queries       : {n_q:,}")
    print(f"  Search QPS    : {args.search_qps_total:.0f}  ({nt} threads × {args.search_qps_total/nt:.1f})")
    print(f"  Insert QPS    : {args.insert_qps_total:.0f}  ({nt} threads × {args.insert_qps_total/nt:.2f})")
    print(f"  Delete QPS    : {args.delete_qps_total:.0f}  (9:1 ratio with insert, REAL remove_ids)")
    print(f"  Duration      : {args.duration_minutes} minutes")
    print()

    # ── Launch threads ─────────────────────────────────────────────────────────
    s_qps = args.search_qps_total / nt
    i_qps = args.insert_qps_total / nt
    d_qps = args.delete_qps_total / nt

    threads = []
    for tid in range(nt):
        t = threading.Thread(
            target=test_thread,
            args=(ss, queries, gt_ids, additional, args.K,
                  tid, nt, s_qps, i_qps, d_qps),
            daemon=True
        )
        threads.append(t)
        t.start()

    stats_t = threading.Thread(target=statistics_thread,
                               args=(ss, result_path), daemon=True)
    stats_t.start()

    print(f"=== Test Started ({args.duration_minutes} minutes) ===")
    time.sleep(args.duration_minutes * 60)

    print("\n=== Stopping Test ===")
    ss.stop = True
    for t in threads:
        t.join(timeout=5)
    stats_t.join(timeout=65)

    print(f"\n=== Test Complete ===")
    print(f"  Total searches : {ss.total_searches:,}")
    print(f"  Total inserts  : {ss.total_inserts:,} attempted / {ss.successful_inserts:,} success")
    print(f"  Total deletes  : {ss.total_deletes:,} attempted / {ss.successful_deletes:,} success (real)")
    print(f"  Index ntotal   : {ss.index.ntotal:,}")
    print(f"  Results saved  : {result_path}")


if __name__ == "__main__":
    main()
