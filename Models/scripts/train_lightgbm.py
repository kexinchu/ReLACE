#!/usr/bin/env python3
"""
Train LightGBM model with different feature combinations.
Trace-only features: nef, nstep, ninsert, ndis, dclosest, dfurthest, avg, var, p10..p90 (17 total).
"""

import numpy as np
import lightgbm as lgb
import json
import sys
import os
from typing import Tuple, List, Dict
from sklearn.model_selection import train_test_split

# Trace-only features (17 total): 0-3 index, 4-7 distance, 8-16 percentiles p10..p90

def get_feature_mask(feature_set: str, n_total_features: int) -> np.ndarray:
    """
    Get feature mask. Uses all 17 trace-only features (8 base + 9 percentiles).
    """
    mask = np.zeros(n_total_features, dtype=bool)
    n_use = min(17, n_total_features)
    mask[:n_use] = True
    return mask

def train_lightgbm_model_with_features(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    train_recalls: np.ndarray,
    feature_mask: np.ndarray,
    num_trees: int = 500,  # Increased default from 300
    max_depth: int = 20,
    learning_rate: float = 0.02,  # Reduced from 0.05 for better convergence
    use_correlation_loss: bool = True
) -> Tuple[lgb.Booster, Dict]:
    """
    Train LightGBM model with selected features.
    
    Returns:
        Trained model and evaluation metrics
    """
    # Apply feature mask
    selected_features = train_features[:, feature_mask]
    
    print(f"Training with {np.sum(feature_mask)} features (out of {train_features.shape[1]})")
    
    # Split into train/eval (90%/10%)
    train_size = int(len(selected_features) * 0.9)
    eval_size = len(selected_features) - train_size
    
    # Shuffle before splitting
    indices = np.arange(len(selected_features))
    np.random.seed(42)
    np.random.shuffle(indices)
    
    train_idx = indices[:train_size]
    eval_idx = indices[train_size:]
    
    train_features_subset = selected_features[train_idx]
    train_targets_subset = train_targets[train_idx]
    train_recalls_subset = train_recalls[train_idx]
    
    eval_features_subset = selected_features[eval_idx]
    eval_targets_subset = train_targets[eval_idx]
    eval_recalls_subset = train_recalls[eval_idx]
    
    print(f"  Train samples: {len(train_features_subset)}")
    print(f"  Eval samples: {len(eval_features_subset)}")
    
    # Create sample weights for training (improved strategy for imbalanced data)
    # Since 53% of targets are 0, we need to give more weight to non-zero samples
    if use_correlation_loss:
        sample_weights = np.ones(len(train_targets_subset))
        zero_count = np.sum(train_targets_subset == 0)
        non_zero_count = len(train_targets_subset) - zero_count
        
        # Improved weighting strategy for imbalanced regression
        # Focus more on non-zero samples, especially high g(q) values
        if zero_count > 0 and non_zero_count > 0:
            # Base weights: balance zero vs non-zero
            zero_weight = 0.5  # Reduce weight for zero samples
            non_zero_base_weight = zero_count / non_zero_count * 2.0  # Increase weight for non-zero
            
            for i in range(len(train_targets_subset)):
                g_q = train_targets_subset[i]
                if g_q == 0:
                    sample_weights[i] = zero_weight
                else:
                    # Progressive weighting based on g(q) value
                    # Higher g(q) = more important for repair decision
                    if g_q >= 0.5:
                        sample_weights[i] = non_zero_base_weight * (1.0 + g_q * 3.0)  # Very high weight
                    elif g_q >= 0.3:
                        sample_weights[i] = non_zero_base_weight * (1.0 + g_q * 2.5)
                    elif g_q >= 0.1:
                        sample_weights[i] = non_zero_base_weight * (1.0 + g_q * 2.0)
                    else:
                        sample_weights[i] = non_zero_base_weight * (1.0 + g_q * 1.5)
            
            # Normalize weights to prevent numerical issues
            sample_weights = sample_weights / np.mean(sample_weights)
            # Cap maximum weight to prevent extreme outliers
            max_weight = np.percentile(sample_weights, 99)
            sample_weights = np.clip(sample_weights, 0.1, max_weight)
            sample_weights = sample_weights / np.mean(sample_weights)  # Renormalize
        else:
            # Fallback: weight by g(q) value
            for i in range(len(train_targets_subset)):
                g_q = train_targets_subset[i]
                if g_q >= 0.2:
                    sample_weights[i] = np.power(g_q, 1.5) * 5.0 + 0.1
                elif g_q >= 0.1:
                    sample_weights[i] = np.power(g_q, 1.2) * 3.0 + 0.1
                else:
                    sample_weights[i] = g_q * 2.0 + 0.1
            sample_weights = sample_weights / np.mean(sample_weights)
        
        train_data = lgb.Dataset(train_features_subset, label=train_targets_subset, weight=sample_weights)
    else:
        train_data = lgb.Dataset(train_features_subset, label=train_targets_subset)
    
    eval_data = lgb.Dataset(eval_features_subset, label=eval_targets_subset)
    
    # Parameters (optimized for regression with imbalanced targets and higher correlation)
    # Key optimizations:
    # 1. Lower learning rate for better convergence
    # 2. More complex trees (lower min_child_samples)
    # 3. Less regularization to allow more learning
    optimized_lr = min(learning_rate, 0.02)  # Cap at 0.02 for better convergence
    
    num_leaves = min(2 ** max_depth, 32768)
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': num_leaves,
        'max_depth': max_depth,
        'learning_rate': optimized_lr,
        'feature_fraction': 0.8,  # Balanced feature sampling
        'bagging_fraction': 0.8,  # Balanced bagging
        'bagging_freq': 5,
        'min_child_samples': 10,  # Reduced from 20 to allow more complex trees
        'lambda_l1': 0.01,  # Reduced regularization
        'lambda_l2': 0.01,  # Reduced regularization
        'min_gain_to_split': 0.0,
        'min_data_in_leaf': 10,  # Reduced to allow finer splits
        'max_bin': 255,
        'verbose': -1,
        'seed': 42,
        'force_row_wise': True,
        'max_delta_step': 0.0,  # Allow larger step sizes
        'subsample_for_bin': 200000,  # Use more samples for binning
    }
    
    # Train model with improved callbacks
    # Use much more patience for early stopping to allow better convergence
    # Also track both train and eval to monitor overfitting
    callbacks = [
        lgb.log_evaluation(period=100),  # Log every 100 rounds
        lgb.early_stopping(stopping_rounds=500, verbose=True, first_metric_only=True)  # Much more patience (500 rounds)
    ]
    
    # Train with both train and eval sets to monitor overfitting
    model = lgb.train(
        params,
        train_data,
        num_boost_round=num_trees,
        valid_sets=[train_data, eval_data],  # Monitor both to see overfitting
        valid_names=['train', 'eval'],
        callbacks=callbacks
    )
    
    # Evaluate with additional metrics
    train_pred = model.predict(train_features_subset, num_iteration=model.best_iteration)
    eval_pred = model.predict(eval_features_subset, num_iteration=model.best_iteration)
    
    # Clamp predictions to [0, 1] since g(q) is in [0, 1]
    train_pred = np.clip(train_pred, 0.0, 1.0)
    eval_pred = np.clip(eval_pred, 0.0, 1.0)
    
    train_mse = np.mean((train_pred - train_targets_subset) ** 2)
    eval_mse = np.mean((eval_pred - eval_targets_subset) ** 2)
    
    train_mae = np.mean(np.abs(train_pred - train_targets_subset))
    eval_mae = np.mean(np.abs(eval_pred - eval_targets_subset))
    
    train_corr = np.corrcoef(train_pred, train_targets_subset)[0, 1]
    eval_corr = np.corrcoef(eval_pred, eval_targets_subset)[0, 1]
    
    # R-squared
    train_r2 = 1 - (np.sum((train_targets_subset - train_pred) ** 2) / 
                    np.sum((train_targets_subset - np.mean(train_targets_subset)) ** 2))
    eval_r2 = 1 - (np.sum((eval_targets_subset - eval_pred) ** 2) / 
                   np.sum((eval_targets_subset - np.mean(eval_targets_subset)) ** 2))
    
    metrics = {
        'train_mse': float(train_mse),
        'eval_mse': float(eval_mse),
        'train_mae': float(train_mae),
        'eval_mae': float(eval_mae),
        'train_correlation': float(train_corr),
        'eval_correlation': float(eval_corr),
        'train_r2': float(train_r2),
        'eval_r2': float(eval_r2),
        'best_iteration': int(model.best_iteration),
        'num_features': int(np.sum(feature_mask)),
    }
    
    print(f"  Train - MSE: {train_mse:.6f}, MAE: {train_mae:.6f}, R²: {train_r2:.4f}, Corr: {train_corr:.4f}")
    print(f"  Eval  - MSE: {eval_mse:.6f}, MAE: {eval_mae:.6f}, R²: {eval_r2:.4f}, Corr: {eval_corr:.4f}")
    
    return model, metrics

def main():
    if len(sys.argv) < 4:
        print("Usage: train_lightgbm_with_feature_combinations.py <feature_cache_path> <output_dir> <num_trees> [max_depth] [learning_rate]")
        sys.exit(1)
    
    feature_cache_path = sys.argv[1]
    output_dir = sys.argv[2]
    num_trees = int(sys.argv[3]) if len(sys.argv) > 3 else 500  # Increased default
    max_depth = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    learning_rate = float(sys.argv[5]) if len(sys.argv) > 5 else 0.02  # Reduced default for better convergence
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load features from binary file
    print(f"Loading features from {feature_cache_path}...")
    with open(feature_cache_path, 'rb') as f:
        n_samples = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
        n_features = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
        
        print(f"  Samples: {n_samples}, Features: {n_features}")
        
        features = np.frombuffer(f.read(n_samples * n_features * 4), dtype=np.float32)
        features = features.reshape(n_samples, n_features)
        
        targets = np.frombuffer(f.read(n_samples * 4), dtype=np.float32)
        recalls = np.frombuffer(f.read(n_samples * 4), dtype=np.float32)
    
    print(f"Loaded {len(features)} samples")
    print(f"Target range: [{np.min(targets):.6f}, {np.max(targets):.6f}]")
    print(f"Mean target (g(q)): {np.mean(targets):.6f}")
    
    # Train 4 models with different feature combinations
    # feature_sets = ['base', 'base+plateau', 'base+exploration', 'base+proxy']
    feature_sets = ['base']
    results = {}
    
    for feature_set in feature_sets:
        print(f"\n{'='*60}")
        print(f"Training model: {feature_set}")
        print(f"{'='*60}")
        
        try:
            feature_mask = get_feature_mask(feature_set, n_features)
            
            model, metrics = train_lightgbm_model_with_features(
                features,
                targets,
                recalls,
                feature_mask,
                num_trees=num_trees,
                max_depth=max_depth,
                learning_rate=learning_rate,
                use_correlation_loss=True
            )
            
            # Save model
            model_path = os.path.join(output_dir, f"model_{feature_set.replace('+', '_')}.lgbm")
            model.save_model(model_path)
            print(f"Model saved to {model_path}")
            
            # Save feature mask and metrics
            mask_path = os.path.join(output_dir, f"feature_mask_{feature_set.replace('+', '_')}.json")
            with open(mask_path, 'w') as f:
                json.dump({
                    'feature_set': feature_set,
                    'feature_indices': [int(i) for i in np.where(feature_mask)[0]],
                    'metrics': metrics
                }, f, indent=2)
            
            results[feature_set] = metrics
            
        except Exception as e:
            print(f"Error training {feature_set}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save summary
    summary_path = os.path.join(output_dir, "training_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("Training Summary")
    print(f"{'='*60}")
    for feature_set, metrics in results.items():
        print(f"{feature_set}:")
        print(f"  Eval MSE: {metrics['eval_mse']:.6f}")
        print(f"  Eval Correlation: {metrics['eval_correlation']:.4f}")
    
    print(f"\nSummary saved to {summary_path}")

if __name__ == '__main__':
    main()

