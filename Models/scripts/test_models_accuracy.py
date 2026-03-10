#!/usr/bin/env python3
"""
Test trained models (linear, tree, forest, GBDT, MLP) on the test set: accuracy and scatter.
Produces a grid figure: one subplot per model, Actual Hardness vs Predicted Hardness,
with ideal diagonal. Optionally --single saves one model's scatter only.
"""

import argparse
import json
import os
import sys
from typing import Any

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
        description="Test four trained models and plot hardness (1-recall) vs predicted g(q) for 1000 queries."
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
    parser.add_argument(
        "--model",
        type=str,
        default="gbdt",
        choices=MODEL_NAMES,
        help="Model to use for the single Recall vs Predicted Hardness plot (default: gbdt)",
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="Additionally save a single-model scatter plot (default: only 2x2 for all models)",
    )
    parser.add_argument("--n-points", type=int, default=1000, help="Number of points in scatter (default: 1000)")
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
    n_test = len(X_test)
    print(f"  Test set size: {n_test}")

    # Select N queries from test set (fixed seed for reproducibility)
    n_plot = min(args.n_points, n_test)
    rng = np.random.default_rng(args.seed + 1)
    sel = rng.choice(n_test, size=n_plot, replace=False)
    X_sel = X_test[sel]
    y_sel = recalls_test[sel]
    hardness_sel = 1.0 - y_sel  # hardness = 1 - recall
    print(f"  Selected {n_plot} queries for scatter plot.")

    k_hard = max(100, int(n_test * 0.05))
    gt_hard_k = np.argsort(y_sel)[:k_hard]  # indices of k actually hardest

    # GBDT (LightGBM) expects consistent feature names; use DataFrames to avoid sklearn warning
    feature_names = [f"f{i}" for i in range(X_sel.shape[1])]
    X_sel_df = pd.DataFrame(X_sel, columns=feature_names)

    # Load models and predict (MLP: try .joblib first, then .pt + scaler)
    results = {}
    for name in MODEL_NAMES:
        path_joblib = os.path.join(args.model_dir, f"model_{name}.joblib")
        path_pt = os.path.join(args.model_dir, f"model_{name}.pt")
        path_scaler = os.path.join(args.model_dir, f"scaler_{name}.pkl")
        # MLP-Sep uses model_mlp_sep.pt / scaler_mlp_sep.pkl
        artifact_name = "mlp-sep" if name.strip().lower() == "mlp_sep" else name
        path_pt_sep = os.path.join(args.model_dir, f"model_{artifact_name}.pt")
        path_scaler_sep = os.path.join(args.model_dir, f"scaler_{artifact_name}.pkl")
        model = None
        if os.path.isfile(path_joblib):
            model = joblib.load(path_joblib)
        elif name.strip().lower() == "mlp" and _MLPRegressor is not None and os.path.isfile(path_pt) and os.path.isfile(path_scaler):
            model = _MLPRegressor.load_artifacts(args.model_dir, name)
        elif name.strip().lower() == "mlp_sep" and _MLPRegressorSep is not None and os.path.isfile(path_pt_sep) and os.path.isfile(path_scaler_sep):
            model = _MLPRegressorSep.load_artifacts(args.model_dir, artifact_name, device="cpu")
        if model is None:
            print(f"Warning: model not found {path_joblib} (and for MLP/MLP-Sep: {path_pt}), skipping.")
            continue
        if name.strip().lower() == "gbdt":
            pred = model.predict(X_sel_df)
        else:
            pred = model.predict(X_sel)  # mlp, mlp_sep, linear, tree, forest use numpy
        pred = np.asarray(pred, dtype=np.float64).ravel()
        pred = np.clip(pred, 0.0, None)
        # Model top-k hardest = lowest predicted recall (smallest pred)
        pred_hard_k = np.argsort(pred)[:k_hard]
        overlap = len(set(pred_hard_k) & set(gt_hard_k)) / k_hard
        results[name] = {
            "pred": pred,
            "mse": float(np.mean((pred - y_sel) ** 2)),
            "mae": float(np.mean(np.abs(pred - y_sel))),
            "corr": float(np.corrcoef(pred, y_sel)[0, 1]) if len(pred) > 1 else 0.0,
            "hardness_overleap": float(overlap),
        }

        print(name, results[name]["hardness_overleap"])

    if not results:
        print("Error: no models loaded.")
        sys.exit(1)

    actual_recall = 1.0 - y_sel
    n_pts = len(actual_recall)
    names_display = {
        "linear_regression": "Linear regression",
        "decision_tree": "Decision tree",
        "random_forest": "Random forest",
        "gbdt": "GBDT",
        "mlp": "MLP",
        "mlp_sep": "MLP-Sep",
    }

    # Grid figure: one subplot per model, Actual Recall (x) vs Predicted Hardness (y), with (0,1)-(1,0) auxiliary line
    n_models = len(results)
    ncols = 5
    nrows = (len(MODEL_NAMES) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols * 0.6, 4.8 * nrows * 0.6), squeeze=False)
    axes = axes.ravel()
    for idx, name in enumerate(MODEL_NAMES):
        if name not in results:
            axes[idx].set_visible(False)
            continue
        ax = axes[idx]
        data = results[name]
        predicted_hardness = 1.0 - np.clip(data["pred"], 0.0, 1.0)
        corr = float(np.corrcoef(actual_recall, predicted_hardness)[0, 1]) if len(actual_recall) > 1 else 0.0
        ax.scatter(actual_recall, predicted_hardness, alpha=0.5, s=20, c="tab:blue", edgecolors="none")
        ax.plot([0.0, 1.0], [0.0, 1.0], "k--", alpha=0.5, linewidth=1.5)
        ax.set_xlabel("Actual Hardness")
        ax.set_ylabel("Predicted Hardness")
        ax.set_title(f"{names_display.get(name, name)} (Correlation: {corr:.4f})", fontsize=11)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.3, color="lightgray")
        ax.legend(loc="upper left", fontsize=11)
    for j in range(len(MODEL_NAMES), len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    out_path = args.output or os.path.join(args.model_dir, "hardness_vs_prediction.pdf")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", format="pdf")
    plt.close()
    print(f"\n4-panel plot saved to {out_path}")

    # Optional: single-model scatter (with same auxiliary line)
    if args.single:
        use_model = args.model if args.model in results else next(iter(results))
        data = results[use_model]
        predicted_hardness = 1.0 - np.clip(data["pred"], 0.0, 1.0)
        corr = float(np.corrcoef(actual_recall, predicted_hardness)[0, 1]) if len(actual_recall) > 1 else 0.0
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(actual_recall, predicted_hardness, alpha=0.5, s=20, c="tab:blue", edgecolors="none")
        ax.plot([0, 1], [1, 0], "k--", alpha=0.5, linewidth=1.5, label="ideal (0,1)–(1,0)")
        ax.set_xlabel("Actual Recall")
        ax.set_ylabel("Predicted Hardness")
        ax.set_title(f"Hardness Predictor: Recall vs Predicted Hardness\n(Correlation: {corr:.4f}, N={n_pts})", fontsize=11)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.3, color="lightgray")
        ax.legend(loc="upper right", fontsize=11)
        plt.tight_layout()
        single_path = os.path.join(args.model_dir, "hardness_vs_prediction_single.png")
        plt.savefig(single_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Single-model plot saved to {single_path}")

    # Save numeric results
    out_json = os.path.splitext(out_path)[0] + ".json"
    summary = {
        name: {
            "mse": data["mse"],
            "mae": data["mae"],
            "correlation": data["corr"],
            "hardness_overleap": data["hardness_overleap"],
        }
        for name, data in results.items()
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Metrics saved to {out_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
