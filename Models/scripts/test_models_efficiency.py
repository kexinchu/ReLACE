#!/usr/bin/env python3
"""
Test per-request inference latency (ms) and accuracy of trained models (linear, tree, forest, GBDT, MLP).
Each timed run calls predict on a single sample (one row); reports mean, std, median, p99 latency in ms.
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

# MLP / MLP-Sep: optional load from .pt + scaler if .joblib missing (efficiency: CPU inference only)
try:
    from models import MLPRegressor as _MLPRegressor, MLPRegressorSep as _MLPRegressorSep
except ImportError:
    _MLPRegressor = None
    _MLPRegressorSep = None


# Default paths (same as train_and_test)
_models_root_for_paths = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_PATH = os.path.join(
    _models_root_for_paths,
    "../data", "Text2Image10M", "hardness_features_2000q.bin",
)
DEFAULT_MODEL_DIR = os.path.join(_models_root_for_paths, "model_path")
if os.path.isdir(os.path.join(DEFAULT_MODEL_DIR, "t2i-10M")):
    DEFAULT_MODEL_DIR = os.path.join(DEFAULT_MODEL_DIR, "t2i-10M")

MODEL_NAMES = [
    # "linear_regression",
    "mlp",
    "mlp_sep",
    "decision_tree",
    "random_forest",
    "gbdt",
]


def measure_latency_ms(
    model: Any,
    X: np.ndarray,
    X_df: Any,
    name: str,
) -> Dict[str, float]:
    """Per-request latency: predict one sample at a time, return latency stats in ms (mean, std, median, p99)."""
    is_gbdt = name.strip().lower() == "gbdt"
    n_samples = len(X)

    use_df = is_gbdt
    # Warmup: a few single-request predicts
    for i in range(5):
        if use_df:
            model.predict(X_df)
        else:
            model.predict(X)

    # Timed runs: one request per call (per-request latency)
    times_ms: List[float] = []
    # MLP/MLP-Sep use numpy; GBDT uses DataFrame
    use_df = is_gbdt
    for idx in range(n_samples):
        one_x = X[idx : idx + 1]
        one_df = X_df.iloc[idx : idx + 1] if use_df else None
        t0 = time.perf_counter()
        if use_df:
            model.predict(one_df)
        else:
            model.predict(one_x)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    times_ms = np.array(times_ms)
    return {
        "latency_mean_ms": float(np.mean(times_ms)),
        "latency_std_ms": float(np.std(times_ms)),
        "latency_median_ms": float(np.median(times_ms)),
        "latency_p99_ms": float(np.percentile(times_ms, 99)),
    }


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
        description="Test inference latency (ms) and accuracy of trained models (linear, tree, forest, GBDT, MLP)."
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
        "--output",
        type=str,
        default=None,
        help="Output plot path (default: <model_dir>/hardness_vs_prediction.png)",
    )
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default=None, help="Save latency + metrics to this JSON path")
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

    # Same split as training
    X_test, recalls_test, _ = train_test_split(
        features, targets, recalls, test_ratio=args.test_ratio, seed=args.seed
    )
    n_test = min(100, len(X_test))
    print(f"  Test set size: {n_test}")

    # Select 1000 queries from test set (fixed seed for reproducibility)
    rng = np.random.default_rng(args.seed + 1)
    sel = rng.choice(n_test, size=n_test, replace=False)
    X_sel = X_test[sel]
    y_sel = recalls_test[sel]
    print(f"  Selected {n_test} queries for scatter plot.")

    # GBDT (LightGBM) expects consistent feature names; use DataFrames to avoid sklearn warning
    feature_names = [f"f{i}" for i in range(X_sel.shape[1])]
    X_sel_df = pd.DataFrame(X_sel, columns=feature_names)

    # Load models (MLP: try .joblib first, then .pt + scaler), predict once for metrics, then measure latency (ms)
    results = {}
    for name in MODEL_NAMES:
        path_joblib = os.path.join(args.model_dir, f"model_{name}.joblib")
        path_pt = os.path.join(args.model_dir, f"model_{name}.pt")
        path_scaler = os.path.join(args.model_dir, f"scaler_{name}.pkl")
        artifact_name = "mlp-sep" if name.strip().lower() == "mlp_sep" else name
        path_pt_sep = os.path.join(args.model_dir, f"model_{artifact_name}.pt")
        path_scaler_sep = os.path.join(args.model_dir, f"scaler_{artifact_name}.pkl")
        model = None
        if os.path.isfile(path_joblib):
            model = joblib.load(path_joblib)
        elif name.strip().lower() == "mlp" and _MLPRegressor is not None and os.path.isfile(path_pt) and os.path.isfile(path_scaler):
            model = _MLPRegressor.load_artifacts(args.model_dir, name, device="cpu")
        elif name.strip().lower() == "mlp_sep" and _MLPRegressorSep is not None and os.path.isfile(path_pt_sep) and os.path.isfile(path_scaler_sep):
            model = _MLPRegressorSep.load_artifacts(args.model_dir, artifact_name, device="cpu")
        if model is None:
            print(f"Warning: model not found {path_joblib} (and for MLP/MLP-Sep: {path_pt}), skipping.")
            continue
        is_gbdt = name.strip().lower() == "gbdt"
        X_in = X_sel_df if is_gbdt else X_sel  # mlp, mlp_sep use numpy
        pred = model.predict(X_in)
        pred = np.asarray(pred, dtype=np.float64).ravel()
        pred = np.clip(pred, 0.0, None)
        latency = measure_latency_ms(
            model, X_sel, X_sel_df, name,
        )
        results[name] = {
            "pred": pred,
            "mse": float(np.mean((pred - y_sel) ** 2)),
            "mae": float(np.mean(np.abs(pred - y_sel))),
            "corr": float(np.corrcoef(pred, y_sel)[0, 1]) if len(pred) > 1 else 0.0,
            **latency,
        }
        print(f"  {name}: latency_mean={latency['latency_mean_ms']:.2f} ms  "
              f"median={latency['latency_median_ms']:.2f} ms  p99={latency['latency_p99_ms']:.2f} ms  "
              f"MSE={results[name]['mse']:.6f}  MAE={results[name]['mae']:.6f}")

    if not results:
        print("Error: no models loaded.")
        sys.exit(1)

    # Summary table (per-request latency in ms)
    print("\n" + "=" * 80)
    print("Per-request inference latency (ms) — mean / median / p99")
    print("=" * 80)
    for name, data in results.items():
        print(f"  {name:20s}  mean={data['latency_mean_ms']:8.2f} ms  "
              f"median={data['latency_median_ms']:8.2f} ms  p99={data['latency_p99_ms']:8.2f} ms  "
              f"std={data['latency_std_ms']:.2f} ms")

    if args.output_json:
        out = {name: {k: v for k, v in data.items() if k != "pred"} for name, data in results.items()}
        with open(args.output_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nMetrics + latency saved to {args.output_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
