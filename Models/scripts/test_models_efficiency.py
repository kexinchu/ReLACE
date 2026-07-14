#!/usr/bin/env python3
"""
Test inference latency (ms) of trained models (linear, tree, forest, GBDT, MLP) vs batch size.
- All models use 1 CPU core only.
- Batch sizes: 1, 2, 4, 8, 16, 32, 64, 128, 256; each batch_size at least 10 runs, report mean latency.
- GBDT: trained with 2000 trees but inference uses only 200 trees (num_iteration=200).
"""

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Tuple

# Restrict to 1 CPU core before importing numpy/OpenMP-backed libs
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import joblib

# Add Models root and scripts dir for imports
_scripts_dir = os.path.dirname(os.path.abspath(__file__))
_models_root = os.path.dirname(_scripts_dir)
sys.path.insert(0, _models_root)
sys.path.insert(0, _scripts_dir)

from load_bin_data import load_hardness_bin

# MLP / MLP-Sep: optional load from .pt + scaler if .joblib missing
try:
    from models import MLPRegressor as _MLPRegressor, MLPRegressorSep as _MLPRegressorSep
except ImportError:
    _MLPRegressor = None
    _MLPRegressorSep = None

# GBDT inference: use only this many trees (model may be trained with 2000)
GBDT_NUM_TREES_INFERENCE = 200

# Default paths
_models_root_for_paths = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_PATH = os.path.join(
    _models_root_for_paths,
    "../data", "Text2Image10M", "hardness_features_2000q.bin",
)
DEFAULT_MODEL_DIR = os.path.join(_models_root_for_paths, "model_path")
if os.path.isdir(os.path.join(DEFAULT_MODEL_DIR, "t2i-10M")):
    DEFAULT_MODEL_DIR = os.path.join(DEFAULT_MODEL_DIR, "t2i-10M")
if os.path.isdir(os.path.join(DEFAULT_MODEL_DIR, "t2i-10M-v4")):
    DEFAULT_MODEL_DIR = os.path.join(DEFAULT_MODEL_DIR, "t2i-10M-v4")

MODEL_NAMES = [
    "mlp",
    "mlp_sep",
    "decision_tree",
    "random_forest",
    "gbdt",
]

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
MIN_RUNS_PER_BATCH_SIZE = 10


@contextmanager
def _torch_load_cpu():
    """Temporarily patch torch.load to use map_location='cpu' (for loading CUDA-saved models on CPU)."""
    orig_load = None
    try:
        import torch
        orig_load = torch.load
        def _load(*args, **kwargs):
            kwargs.setdefault("map_location", "cpu")
            return orig_load(*args, **kwargs)
        torch.load = _load
        yield
    finally:
        if orig_load is not None:
            try:
                import torch
                torch.load = orig_load
            except Exception:
                pass


def _predict_gbdt(model: Any, X_batch_df: pd.DataFrame, num_iteration: int = GBDT_NUM_TREES_INFERENCE):
    """GBDT predict using only num_iteration trees."""
    return model.predict(X_batch_df, num_iteration=num_iteration)


def measure_batch_latency_ms(
    model: Any,
    name: str,
    X: np.ndarray,
    X_df: pd.DataFrame,
    batch_size: int,
    n_runs: int,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    """
    Measure mean latency (ms) per batch for given batch_size.
    For each run we pick a random contiguous batch; at least n_runs runs, then mean and std.
    """
    n = len(X)
    if batch_size > n:
        return np.nan, np.nan
    max_start = n - batch_size
    if max_start < 0:
        return np.nan, np.nan

    is_gbdt = name.strip().lower() == "gbdt"
    use_df = is_gbdt

    # Warmup: a few batch predicts
    for _ in range(3):
        start = 0
        end = start + batch_size
        if use_df:
            _predict_gbdt(model, X_df.iloc[start:end])
        else:
            model.predict(X[start:end])

    times_ms: List[float] = []
    for _ in range(n_runs):
        start = int(rng.integers(0, max_start + 1))
        end = start + batch_size
        t0 = time.perf_counter()
        if use_df:
            _predict_gbdt(model, X_df.iloc[start:end])
        else:
            model.predict(X[start:end])
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    times_ms = np.array(times_ms)
    return float(np.mean(times_ms)), float(np.std(times_ms))


def train_test_split(features, targets, recalls, test_ratio=0.2, seed=42):
    """Same split logic as train_and_test.py for reproducibility."""
    n = len(features)
    n_test = int(n * test_ratio)
    n_train = n - n_test
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    train_idx, test_idx = idx[:n_train], idx[n_train:]
    return (
        features[test_idx], recalls[test_idx], test_idx,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Test inference latency (ms) vs batch size for all models; 1 CPU core; GBDT uses 200 trees.",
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
        help="Directory containing model_*.joblib files",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Test set ratio",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-runs",
        type=int,
        default=MIN_RUNS_PER_BATCH_SIZE,
        help=f"Number of runs per batch size for averaging (default: {MIN_RUNS_PER_BATCH_SIZE})",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Save latency table to this JSON path",
    )
    args = parser.parse_args()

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
    # Need enough samples for max batch_size * n_runs (e.g. 256 * 10)
    n_use = min(max(max(BATCH_SIZES) * max(args.n_runs, MIN_RUNS_PER_BATCH_SIZE), 3000), len(X_test))
    rng = np.random.default_rng(args.seed + 1)
    idx_sel = rng.choice(len(X_test), size=n_use, replace=False)
    X_sel = X_test[idx_sel]
    feature_names = [f"f{i}" for i in range(X_sel.shape[1])]
    X_sel_df = pd.DataFrame(X_sel, columns=feature_names)
    print(f"  Using {n_use} test samples. Batch sizes: {BATCH_SIZES}")
    print(f"  Runs per batch size: {args.n_runs}. GBDT inference trees: {GBDT_NUM_TREES_INFERENCE}")
    print("  1 CPU core (OMP_NUM_THREADS=1, n_jobs=1 for tree/forest/GBDT).")

    # Load models and restrict to 1 thread
    models: Dict[str, Any] = {}
    for name in MODEL_NAMES:
        # GBDT may be saved as model_gbdt_2000.joblib (2000 trees trained, we use 200 at inference)
        path_joblib = os.path.join(args.model_dir, f"model_{name}.joblib")
        if name.strip().lower() == "gbdt" and not os.path.isfile(path_joblib):
            path_joblib_2000 = os.path.join(args.model_dir, "model_gbdt_2000.joblib")
            if os.path.isfile(path_joblib_2000):
                path_joblib = path_joblib_2000
        path_pt = os.path.join(args.model_dir, f"model_{name}.pt")
        path_scaler = os.path.join(args.model_dir, f"scaler_{name}.pkl")
        artifact_name = "mlp-sep" if name.strip().lower() == "mlp_sep" else name
        path_pt_sep = os.path.join(args.model_dir, f"model_{artifact_name}.pt")
        path_scaler_sep = os.path.join(args.model_dir, f"scaler_{artifact_name}.pkl")
        model = None
        if os.path.isfile(path_joblib):
            try:
                with _torch_load_cpu():
                    model = joblib.load(path_joblib)
            except Exception as e:
                print(f"  Warning: failed to load {name} from joblib: {e}, trying .pt if MLP.")
                model = None
        if model is None and name.strip().lower() == "mlp" and _MLPRegressor is not None and os.path.isfile(path_pt) and os.path.isfile(path_scaler):
            model = _MLPRegressor.load_artifacts(args.model_dir, name, device="cpu")
        if model is None and name.strip().lower() == "mlp_sep" and _MLPRegressorSep is not None and os.path.isfile(path_pt_sep) and os.path.isfile(path_scaler_sep):
            model = _MLPRegressorSep.load_artifacts(args.model_dir, artifact_name, device="cpu")
        if model is None:
            print(f"  Warning: model not found for {name}, skipping.")
            continue
        # Force CPU inference (MLP/MLP_sep may have been saved with cuda)
        if hasattr(model, "_device"):
            model._device = "cpu"
        # Force 1 CPU core
        if hasattr(model, "set_params"):
            try:
                model.set_params(n_jobs=1)
            except Exception:
                pass
        if name.strip().lower() in ("mlp", "mlp_sep"):
            try:
                import torch
                torch.set_num_threads(1)
            except Exception:
                pass
        models[name] = model

    if not models:
        print("Error: no models loaded.")
        sys.exit(1)

    # Results: model -> batch_size -> (mean_ms, std_ms)
    results: Dict[str, Dict[int, Dict[str, float]]] = {name: {} for name in models}

    for name, model in models.items():
        print(f"\n  Measuring {name}...")
        for bs in BATCH_SIZES:
            mean_ms, std_ms = measure_batch_latency_ms(
                model, name, X_sel, X_sel_df, bs, args.n_runs, rng
            )
            results[name][bs] = {"mean_ms": mean_ms, "std_ms": std_ms}
            if not np.isnan(mean_ms):
                print(f"    batch_size={bs:3d}  mean_latency={mean_ms:.2f} ms  std={std_ms:.2f} ms")

    # Print summary table: rows = batch_size, columns = models
    print("\n" + "=" * 100)
    print("Latency (ms) per batch — mean over {} runs per cell (1 CPU core)".format(args.n_runs))
    print("GBDT uses {} trees at inference.".format(GBDT_NUM_TREES_INFERENCE))
    print("=" * 100)
    header = "batch_size" + "".join([f"{m:>14s}" for m in models])
    print(header)
    print("-" * len(header))
    for bs in BATCH_SIZES:
        row = f"{bs:>9d}"
        for name in models:
            mean_ms = results[name].get(bs, {}).get("mean_ms", np.nan)
            if np.isnan(mean_ms):
                row += "            --"
            else:
                row += f"{mean_ms:14.2f}"
        print(row)

    # Per-sample latency (mean_ms / batch_size) for reference
    print("\n" + "-" * 100)
    print("Per-sample latency (ms) = batch_latency / batch_size")
    print("-" * 100)
    header2 = "batch_size" + "".join([f"{m:>14s}" for m in models])
    print(header2)
    print("-" * len(header2))
    for bs in BATCH_SIZES:
        row = f"{bs:>9d}"
        for name in models:
            mean_ms = results[name].get(bs, {}).get("mean_ms", np.nan)
            if np.isnan(mean_ms):
                row += "            --"
            else:
                per_sample = mean_ms / bs
                row += f"{per_sample:14.2f}"
        print(row)

    if args.output_json:
        out = {}
        for name in models:
            out[name] = {str(bs): results[name][bs] for bs in BATCH_SIZES}
        with open(args.output_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nResults saved to {args.output_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
