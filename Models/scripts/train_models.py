#!/usr/bin/env python3
"""
Train and test four model families on hardness prediction (g(q) regression):
  (i)   Linear regression
  (ii)  Single decision tree
  (iii) Random forest
  (iv)  Gradient-boosted decision trees (GBDT)

All models use GPU when available: GBDT uses LightGBM GPU; Linear/Tree/Forest use
RAPIDS cuML GPU implementations if cuml is installed, otherwise fall back to CPU.

Usage:
  python train_and_test.py [path_to_data.bin] [--test-ratio 0.2] [--seed 42] [--save-dir out/]
  python train_and_test.py ... --no-gpu   # force CPU for all
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Add Models root and scripts dir for imports
_scripts_dir = os.path.dirname(os.path.abspath(__file__))
_models_root = os.path.dirname(_scripts_dir)
sys.path.insert(0, _models_root)
sys.path.insert(0, _scripts_dir)

from models import get_linear_model, get_tree_model, get_forest_model, get_gbdt_model
from load_bin_data import load_hardness_bin

# Optional GPU backends for Linear / Tree / Forest (RAPIDS cuML)
try:
    from cuml.linear_model import LinearRegression as CuMLLinearRegression
    from cuml.tree import DecisionTreeRegressor as CuMLDecisionTreeRegressor
    from cuml.ensemble import RandomForestRegressor as CuMLRandomForestRegressor
    _HAS_CUML = True
except ImportError:
    CuMLLinearRegression = None
    CuMLDecisionTreeRegressor = None
    CuMLRandomForestRegressor = None
    _HAS_CUML = False


_models_root_for_paths = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_PATH = os.path.join(
    _models_root_for_paths,
    "../data", "Text2Image10M", "hardness_features_cache_multi_ef.bin",
)
DEFAULT_SAVE_DIR = os.path.join(_models_root_for_paths, "model_path", "t2i-10M")


def train_test_split(features, targets, test_ratio=0.2, seed=None):
    n = len(features)
    n_test = int(n * test_ratio)
    n_train = n - n_test
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    train_idx, test_idx = idx[:n_train], idx[n_train:]
    return (
        features[train_idx], targets[train_idx],
        features[test_idx], targets[test_idx],
    )


def evaluate(y_true, y_pred):
    return {
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main():
    parser = argparse.ArgumentParser(description="Train and test hardness prediction models")
    parser.add_argument(
        "data_path",
        nargs="?",
        default=DEFAULT_DATA_PATH,
        help=f"Path to .bin data (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Fraction of data for test (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split and models")
    parser.add_argument("--save-dir", type=str, default=DEFAULT_SAVE_DIR, help=f"Directory to save models and metrics (default: {DEFAULT_SAVE_DIR})")
    parser.add_argument("--no-save", action="store_true", help="Do not save models or metrics")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap total samples for quick runs (optional)")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU and use CPU for all models")
    args = parser.parse_args()
    use_gpu = not args.no_gpu
    save_dir = None if args.no_save else args.save_dir

    if not os.path.isfile(args.data_path):
        print(f"Error: data file not found: {args.data_path}")
        sys.exit(1)

    print("Loading data...")
    features, targets, recalls = load_hardness_bin(args.data_path)
    n_samples, n_features = features.shape
    print(f"  Samples: {n_samples}, Features: {n_features}")
    print(f"  Target g(q): min={targets.min():.6f}, max={targets.max():.6f}, mean={targets.mean():.6f}")

    if args.max_samples is not None and n_samples > args.max_samples:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(n_samples, size=args.max_samples, replace=False)
        features = features[idx]
        targets = targets[idx]
        recalls = recalls[idx]
        n_samples = len(features)
        print(f"  Subsampled to {n_samples} samples")

    X_train, y_train, X_test, y_test = train_test_split(
        features, targets, test_ratio=args.test_ratio, seed=args.seed
    )
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    # GPU: GBDT uses LightGBM device='gpu'; Linear/Tree/Forest use cuML when available
    if use_gpu and not _HAS_CUML:
        print("Note: RAPIDS cuML not found. Linear / Decision tree / Random forest will use CPU. GBDT will use LightGBM GPU.")

    def _get_linear():
        if use_gpu and _HAS_CUML:
            return CuMLLinearRegression()
        return get_linear_model()

    def _get_tree():
        if use_gpu and _HAS_CUML:
            return CuMLDecisionTreeRegressor(random_state=args.seed)
        return get_tree_model(random_state=args.seed)

    def _get_forest():
        if use_gpu and _HAS_CUML:
            return CuMLRandomForestRegressor(random_state=args.seed, n_estimators=100)
        return get_forest_model(random_state=args.seed, n_estimators=100)

    def _get_gbdt():
        return get_gbdt_model(
            random_state=args.seed,
            n_estimators=100,
            device="gpu" if use_gpu else "cpu",
        )

    model_factories = [
        ("Linear regression", _get_linear),
        ("Decision tree", _get_tree),
        ("Random forest", _get_forest),
        ("GBDT", _get_gbdt),
    ]

    results = {}
    for name, get_model in model_factories:
        print(f"\n--- {name} ---")
        model = get_model()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        metrics = evaluate(y_test, y_pred)
        results[name] = metrics
        print(f"  Test MSE:  {metrics['MSE']:.6f}")
        print(f"  Test RMSE: {metrics['RMSE']:.6f}")
        print(f"  Test MAE:  {metrics['MAE']:.6f}")
        print(f"  Test R2:   {metrics['R2']:.6f}")

        if save_dir:
            import joblib
            safe_name = name.lower().replace(" ", "_")
            out_path = os.path.join(save_dir, f"model_{safe_name}.joblib")
            joblib.dump(model, out_path)
            print(f"  Saved: {out_path}")

    # Summary table
    print("\n" + "=" * 70)
    print("Summary (test set)")
    print("=" * 70)
    for name, m in results.items():
        print(f"  {name:20s}  MSE={m['MSE']:.6f}  MAE={m['MAE']:.6f}  R2={m['R2']:.6f}")

    if save_dir:
        metrics_path = os.path.join(save_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nMetrics saved to {metrics_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
