#!/usr/bin/env python3
"""
Train and test four model families on recall prediction (y = recall):
  (i)   Linear regression
  (ii)  Single decision tree
  (iii) Random forest
  (iv)  Gradient-boosted decision trees (GBDT)

Use --focus-low-recall to emphasize low-recall samples (sample weighting);
Tree/Forest/GBDT support sample_weight; Linear does not. Loss remains MSE, but
weighted so errors on low-recall queries count more.

All models use GPU when available: GBDT uses LightGBM GPU; Linear/Tree/Forest
use RAPIDS cuML if cuml is installed, else CPU.

Usage:
  python train_and_test_minidata.py [path_to_data.bin] [--test-ratio 0.2] [--seed 42] [--save-dir out/]
  python train_and_test_minidata.py ... --focus-low-recall --weight-scheme quadratic   # focus on low recall
  python train_and_test_minidata.py ... --no-gpu
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Add Models root and scripts dir for imports
_scripts_dir = os.path.dirname(os.path.abspath(__file__))
_models_root = os.path.dirname(_scripts_dir)
sys.path.insert(0, _models_root)
sys.path.insert(0, _scripts_dir)

from models import get_linear_model, get_tree_model, get_forest_model, get_gbdt_model, get_mlp_model, get_mlp_sep_model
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
    "../data", "Text2Image10M", "hardness_features.bin",
)
DEFAULT_SAVE_DIR = os.path.join(_models_root_for_paths, "model_path", "t2i-10M")


def train_test_split(features, recalls, test_ratio=0.2, seed=None):
    n = len(features)
    n_test = int(n * test_ratio)
    n_train = n - n_test
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    train_idx, test_idx = idx[:n_train], idx[n_train:]
    return (
        features[train_idx], recalls[train_idx],
        features[test_idx], recalls[test_idx],
    )


def evaluate(y_true, y_pred):
    return {
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def evaluate_low_recall(y_true, y_pred, threshold=0.9):
    """Metrics on samples where true recall < threshold (low-recall subset)."""
    mask = y_true < threshold
    if mask.sum() == 0:
        return {"MSE_low": np.nan, "MAE_low": np.nan, "R2_low": np.nan, "n_low": 0}
    return {
        "MSE_low": float(mean_squared_error(y_true[mask], y_pred[mask])),
        "MAE_low": float(mean_absolute_error(y_true[mask], y_pred[mask])),
        "R2_low": float(r2_score(y_true[mask], y_pred[mask])),
        "n_low": int(mask.sum()),
    }


def sample_weights_for_low_recall(
    recall: np.ndarray, 
    t: float = 0.9,
    max_weight: float = 20.0,
    p: float = 2.0,
    eps: float = 1e-8,
    clip_recall: bool = True, 
    return_dtype: np.dtype = np.float32):
    """
    Compute per-sample weights to emphasize low-recall samples.

    - "thresholded_power": w = 1 + (max_weight - 1) * d^p,
        where d = max(0, t - r) / t in [0, 1].
        -> w in [1, max_weight], only boosts samples with r < t.
    """
    r = np.asarray(recall, dtype=np.float64)

    # Handle NaN/Inf robustly: treat invalid recall as "worst" (0.0) so it gets upweighted.
    bad = ~np.isfinite(r)
    if bad.any():
        r = r.copy()
        r[bad] = 0.0

    if clip_recall:
        r = np.clip(r, 0.0, 1.0)

    # thresholded_power
    if not (0.0 < t <= 1.0):
        raise ValueError(f"t must be in (0, 1], got {t}")
    if max_weight < 1.0:
        raise ValueError(f"max_weight must be >= 1, got {max_weight}")
    if p <= 0:
        raise ValueError(f"p must be > 0, got {p}")

    # normalized deficit in [0,1]
    d = np.maximum(0.0, t - r) / max(t, eps)
    w = 1.0 + (max_weight - 1.0) * np.power(d, p)

    return w.astype(return_dtype, copy=False)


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
    parser.add_argument(
        "--focus-low-recall",
        action="store_true",
        help="Focus loss on low-recall samples (sample weighting: higher weight when recall is low)",
    )
    parser.add_argument(
        "--mlp-use-tail",
        action="store_true",
        help="MLP: enable tail auxiliary head (relu(tau-recall), tau=0.9, weight 0.2)",
    )
    parser.add_argument("--mlp-epochs", type=int, default=80, help="MLP training epochs (default: 40)")
    parser.add_argument("--mlp-batch-size", type=int, default=2048, help="MLP batch size (default: 1024, larger = faster)")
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
    print(f"  Recall (y for training): min={recalls.min():.6f}, max={recalls.max():.6f}, mean={recalls.mean():.6f}")

    if args.max_samples is not None and n_samples > args.max_samples:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(n_samples, size=args.max_samples, replace=False)
        features = features[idx]
        targets = targets[idx]
        recalls = recalls[idx]
        n_samples = len(features)
        print(f"  Subsampled to {n_samples} samples")

    X_train, y_train, X_test, y_test = train_test_split(
        features, recalls, test_ratio=args.test_ratio, seed=args.seed
    )
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"  Target (recall): min={y_train.min():.6f}, max={y_train.max():.6f}, mean={y_train.mean():.6f}")

    # GBDT (LightGBM) expects consistent feature names; use DataFrames to avoid sklearn warning
    feature_names = [f"f{i}" for i in range(X_train.shape[1])]
    X_train_df = pd.DataFrame(X_train, columns=feature_names)
    X_test_df = pd.DataFrame(X_test, columns=feature_names)

    # Sample weights: focus loss on low-recall samples (Tree/Forest/GBDT support sample_weight; Linear does not)
    sample_weight_train = None
    if args.focus_low_recall:
        sample_weight_train = sample_weights_for_low_recall(y_train)
        print(f"  Focus low-recall: weight min={sample_weight_train.min():.4f} max={sample_weight_train.max():.4f}")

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
            return CuMLRandomForestRegressor(random_state=args.seed)
        return get_forest_model(random_state=args.seed)

    def _get_gbdt():
        return get_gbdt_model(
            random_state=args.seed,
            device="cpu",
        )

    def _get_mlp():
        return get_mlp_model(
            random_state=args.seed,
            device="cuda" if use_gpu else None,
            use_tail_head=args.mlp_use_tail,
            epochs=args.mlp_epochs,
            batch_size=args.mlp_batch_size,
        )

    def _get_mlp_sep():
        return get_mlp_sep_model(
            random_state=args.seed,
            device="cuda" if use_gpu else None,
            use_tail_head=args.mlp_use_tail,
            epochs=args.mlp_epochs,
            batch_size=args.mlp_batch_size,
        )

    model_factories = [
        # ("Linear regression", _get_linear),
        # ("Decision tree", _get_tree),
        # ("Random forest", _get_forest),
        ("GBDT", _get_gbdt),
        # ("MLP", _get_mlp),
        # ("MLP-Sep", _get_mlp_sep),
    ]

    results = {}
    for name, get_model in model_factories:
        print(f"\n--- {name} ---")
        model = get_model()
        # GBDT (LightGBM): use DataFrames; MLP uses numpy (StandardScaler inside)
        is_gbdt = name.strip().lower() == "gbdt"
        is_mlp = name.strip().lower() in ("mlp", "mlp-sep")
        X_fit = X_train_df if is_gbdt else X_train
        X_pred = X_test_df if is_gbdt else X_test
        # Tree, Forest, GBDT, MLP support sample_weight; Linear/cuML Linear do not
        supports_weights = "linear" not in name.lower()
        if sample_weight_train is not None and supports_weights:
            model.fit(X_fit, y_train, sample_weight=sample_weight_train)
        elif sample_weight_train is not None and not supports_weights:
            model.fit(X_fit, y_train)
            print("  (Linear: no sample_weight; use Tree/Forest/GBDT for low-recall focus)")
        else:
            model.fit(X_fit, y_train)
        # train metrics
        x_pred = model.predict(X_fit)
        metrics_train = evaluate(y_train, x_pred)
        print(f"  Train MSE:  {metrics_train['MSE']:.6f}  RMSE: {np.sqrt(metrics_train['MSE']):.6f}")
        print(f"  Train MAE:  {metrics_train['MAE']:.6f}  R2:   {metrics_train['R2']:.6f}")
        # test metrics
        y_pred = model.predict(X_pred)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        metrics = evaluate(y_test, y_pred)
        low_recall_metrics = evaluate_low_recall(y_test, y_pred, threshold=0.9)
        metrics.update(low_recall_metrics)
        results[name] = metrics
        print(f"  Test MSE:  {metrics['MSE']:.6f}  RMSE: {np.sqrt(metrics['MSE']):.6f}")
        print(f"  Test MAE:  {metrics['MAE']:.6f}  R2:   {metrics['R2']:.6f}")
        if low_recall_metrics["n_low"] > 0:
            print(f"  Low-recall (R<0.9, n={low_recall_metrics['n_low']}): MAE_low={low_recall_metrics['MAE_low']:.6f}  R2_low={low_recall_metrics['R2_low']:.6f}")

        # print(f"model.booster_.num_trees(): {model.booster_.num_trees()}")
        # print(f"model.booster_.trees_to_dataframe(): {model.booster_.trees_to_dataframe()}")

        if save_dir:
            import joblib
            save_name = name.strip().lower()
            out_path = os.path.join(save_dir, f"model_{save_name}.joblib")
            joblib.dump(model, out_path)
            if is_mlp and hasattr(model, "save_artifacts"):
                model.save_artifacts(save_dir, save_name)
                print(f"  Saved: {out_path} + model_{save_name}.pt, scaler_{save_name}.pkl")
            else:
                print(f"  Saved: {out_path}")

    # Summary table
    print("\n" + "=" * 70)
    print("Summary (test set)")
    print("=" * 70)
    for name, m in results.items():
        line = f"  {name:20s}  MSE={m['MSE']:.6f}  MAE={m['MAE']:.6f}  R2={m['R2']:.6f}"
        if m.get("n_low", 0) > 0:
            line += f"  MAE_low={m['MAE_low']:.6f}"
        print(line)

    if save_dir:
        metrics_path = os.path.join(save_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nMetrics saved to {metrics_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
