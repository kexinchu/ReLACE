#!/usr/bin/env python3
"""
Test inference latency (ms) vs batch size for GBDT only.
Batch sizes: 1, 2, 4, 8, 16, 32, 64, 128, 256. Plot line chart: x = batch_size, y = mean latency (ms).
CPU inference; GBDT uses 1 thread only to avoid impacting other programs.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import joblib

# Add Models root and scripts dir for imports
_scripts_dir = os.path.dirname(os.path.abspath(__file__))
_models_root = os.path.dirname(_scripts_dir)
sys.path.insert(0, _models_root)
sys.path.insert(0, _scripts_dir)

from load_bin_data import load_hardness_bin

_models_root_for_paths = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_PATH = os.path.join(
    _models_root_for_paths,
    "../data", "Text2Image10M", "hardness_features_2000q.bin",
)
DEFAULT_MODEL_DIR = os.path.join(_models_root_for_paths, "model_path")
if os.path.isdir(os.path.join(DEFAULT_MODEL_DIR, "t2i-10M-v4")):
    DEFAULT_MODEL_DIR = os.path.join(DEFAULT_MODEL_DIR, "t2i-10M-v4")

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
MODEL_NAME_GBDT = "gbdt"


def measure_batch_latency_ms(
    model: Any,
    X: np.ndarray,
    X_df: pd.DataFrame,
    batch_size: int,
    n_warmup: int = 5,
    min_batches: int = 30,
) -> float:
    """Mean latency (ms) per batch of size batch_size. GBDT uses DataFrame."""
    n = len(X)
    n_batches = n // batch_size
    if n_batches == 0:
        return np.nan
    n_batches = min(n_batches, max(min_batches, 1000))  # cap for large B

    # Warmup
    for _ in range(n_warmup):
        model.predict(X_df.iloc[:batch_size])

    times_ms: List[float] = []
    for i in range(n_batches):
        start = i * batch_size
        end = start + batch_size
        batch_df = X_df.iloc[start:end]
        t0 = time.perf_counter()
        model.predict(batch_df)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    return float(np.mean(times_ms))


def train_test_split(features, targets, recalls, test_ratio=0.2, seed=42):
    n = len(features)
    n_test = int(n * test_ratio)
    n_train = n - n_test
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    train_idx, test_idx = idx[:n_train], idx[n_train:]
    return features[test_idx], recalls[test_idx], test_idx


def main():
    parser = argparse.ArgumentParser(
        description="Test GBDT mean batch latency (ms) vs batch size; plot line chart (x=batch_size, y=mean latency).",
    )
    parser.add_argument(
        "data_path",
        nargs="?",
        default=DEFAULT_DATA_PATH,
        help="Path to .bin feature cache",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=DEFAULT_MODEL_DIR,
        help="Directory containing model_*.joblib / model_*.pt files",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output plot path (default: <model_dir>/latency_vs_batch_size.pdf)",
    )
    parser.add_argument("--test-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default=None,
        help="Comma-separated batch sizes, e.g. 1,2,4,8,16,32,64,128,256 (default: same)",
    )
    parser.add_argument("--output-json", type=str, default=None, help="Save latency table to this JSON path")
    args = parser.parse_args()

    batch_sizes = BATCH_SIZES
    if args.batch_sizes:
        batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",")]

    if not os.path.isfile(args.data_path):
        print(f"Error: data file not found: {args.data_path}")
        sys.exit(1)
    if not os.path.isdir(args.model_dir):
        print(f"Error: model directory not found: {args.model_dir}")
        sys.exit(1)

    print("Loading data...")
    features, targets, recalls = load_hardness_bin(args.data_path)
    n_samples, n_features = features.shape
    print(f"  Samples: {n_samples}, Features: {n_features}")

    X_test, recalls_test, _ = train_test_split(
        features, targets, recalls, test_ratio=args.test_ratio, seed=args.seed
    )
    # Use enough test samples so we have many batches for each batch_size (e.g. 256 * 50)
    n_use = min(max(256 * 100, max(batch_sizes) * 30), len(X_test))
    rng = np.random.default_rng(args.seed + 1)
    idx_sel = rng.choice(len(X_test), size=n_use, replace=False)
    X_sel = X_test[idx_sel]
    feature_names = [f"f{i}" for i in range(X_sel.shape[1])]
    X_sel_df = pd.DataFrame(X_sel, columns=feature_names)
    print(f"  Using {n_use} test samples for batch latency.")

    # Load GBDT only (CPU inference, 1 thread so as not to affect other processes)
    path_joblib = os.path.join(args.model_dir, f"model_{MODEL_NAME_GBDT}.joblib")
    if not os.path.isfile(path_joblib):
        print(f"Error: GBDT model not found at {path_joblib}")
        sys.exit(1)
    # Restrict to 1 CPU core for inference (LightGBM n_jobs=1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    model = joblib.load(path_joblib)
    if hasattr(model, "set_params"):
        try:
            model.set_params(n_jobs=1)
        except Exception:
            pass
    print(f"  Loaded: {MODEL_NAME_GBDT} (n_jobs=1)")

    # Measure mean latency (ms) per batch for each batch_size
    results: Dict[int, float] = {}
    print(f"\n  Measuring {MODEL_NAME_GBDT}...")
    for bs in batch_sizes:
        mean_ms = measure_batch_latency_ms(model, X_sel, X_sel_df, bs)
        results[bs] = mean_ms
        if not np.isnan(mean_ms):
            print(f"    batch_size={bs:3d}  mean_latency={mean_ms:.2f} ms")

    # Line plot: x = batch_size, y = mean latency (ms), GBDT only
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plot.")
        plt = None

    if plt is not None:
        xs = [b for b in batch_sizes if b in results and not np.isnan(results[b])]
        ys = [results[b] for b in xs]
        fig, ax = plt.subplots(figsize=(6.4*0.6, 4.8*0.6))
        ax.plot(xs, ys, "o-", color="tab:blue", linewidth=2, markersize=6, label="GBDT")
        ax.set_xlabel("Batch size", fontsize=11)
        ax.set_ylabel("Mean latency per batch (ms)", fontsize=11)
        ax.set_title("GBDT inference latency vs batch size (CPU)", fontsize=11)
        ax.legend(loc="best", fontsize=11)
        ax.set_xticks(batch_sizes)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out_path = args.output or os.path.join(args.model_dir, "latency_vs_batch_size_gbdt.pdf")
        plt.savefig(out_path, dpi=150, bbox_inches="tight", format="pdf")
        plt.close()
        print(f"\nPlot saved to {out_path}")

    if args.output_json:
        out = {str(k): v for k, v in results.items()}
        with open(args.output_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Latency table saved to {args.output_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
