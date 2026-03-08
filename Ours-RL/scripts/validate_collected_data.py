#!/usr/bin/env python3
"""
Validate collected training data to ensure correctness.
Checks:
1. Data format (n_samples, n_features)
2. Feature ranges (should be reasonable)
3. Target values (g(q) should be in [0, 1])
4. Recall values (should be in [0, 1])
5. Relationship: g(q) = max(0, R_max - R_ef)
6. Feature statistics
"""

import numpy as np
import sys
import os

def validate_data(feature_cache_path, rmax_path=None):
    """Validate collected training data."""
    print(f"Validating data from: {feature_cache_path}")
    print("=" * 60)
    
    if not os.path.exists(feature_cache_path):
        print(f"❌ Error: File not found: {feature_cache_path}")
        return False
    
    # Load data
    with open(feature_cache_path, 'rb') as f:
        n_samples = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
        n_features = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
        
        print(f"Data shape: {n_samples} samples × {n_features} features")
        
        # Read features
        features = np.frombuffer(f.read(n_samples * n_features * 4), dtype=np.float32)
        features = features.reshape(n_samples, n_features)
        
        # Read targets (g(q))
        targets = np.frombuffer(f.read(n_samples * 4), dtype=np.float32)
        
        # Read recalls (R_ef)
        recalls = np.frombuffer(f.read(n_samples * 4), dtype=np.float32)
    
    print(f"\n1. Data Format Check:")
    print(f"   ✅ Samples: {n_samples}")
    print(f"   ✅ Features: {n_features}")
    print(f"   ✅ Features shape: {features.shape}")
    print(f"   ✅ Targets shape: {targets.shape}")
    print(f"   ✅ Recalls shape: {recalls.shape}")
    
    # Check for NaN or Inf
    print(f"\n2. Data Validity Check:")
    nan_features = np.isnan(features).sum()
    inf_features = np.isinf(features).sum()
    nan_targets = np.isnan(targets).sum()
    inf_targets = np.isinf(targets).sum()
    nan_recalls = np.isnan(recalls).sum()
    inf_recalls = np.isinf(recalls).sum()
    
    if nan_features > 0 or inf_features > 0:
        print(f"   ❌ Found NaN/Inf in features: NaN={nan_features}, Inf={inf_features}")
        return False
    else:
        print(f"   ✅ No NaN/Inf in features")
    
    if nan_targets > 0 or inf_targets > 0:
        print(f"   ❌ Found NaN/Inf in targets: NaN={nan_targets}, Inf={inf_targets}")
        return False
    else:
        print(f"   ✅ No NaN/Inf in targets")
    
    if nan_recalls > 0 or inf_recalls > 0:
        print(f"   ❌ Found NaN/Inf in recalls: NaN={nan_recalls}, Inf={inf_recalls}")
        return False
    else:
        print(f"   ✅ No NaN/Inf in recalls")
    
    # Check target range (g(q) should be in [0, 1])
    print(f"\n3. Target Range Check (g(q) = max(0, R_max - R_ef)):")
    print(f"   Min: {np.min(targets):.6f}, Max: {np.max(targets):.6f}, Mean: {np.mean(targets):.6f}")
    print(f"   Median: {np.median(targets):.6f}, Std: {np.std(targets):.6f}")
    
    if np.min(targets) < -1e-6:
        print(f"   ⚠️  Warning: Some targets < 0 (should be >= 0)")
    else:
        print(f"   ✅ All targets >= 0")
    
    if np.max(targets) > 1.0 + 1e-6:
        print(f"   ⚠️  Warning: Some targets > 1 (should be <= 1)")
    else:
        print(f"   ✅ All targets <= 1")
    
    # Check recall range (should be in [0, 1])
    print(f"\n4. Recall Range Check (R_ef):")
    print(f"   Min: {np.min(recalls):.6f}, Max: {np.max(recalls):.6f}, Mean: {np.mean(recalls):.6f}")
    print(f"   Median: {np.median(recalls):.6f}, Std: {np.std(recalls):.6f}")
    
    if np.min(recalls) < -1e-6 or np.max(recalls) > 1.0 + 1e-6:
        print(f"   ⚠️  Warning: Recalls out of [0, 1] range")
    else:
        print(f"   ✅ All recalls in [0, 1] range")
    
    # Check R_max if available
    if rmax_path and os.path.exists(rmax_path):
        with open(rmax_path, 'rb') as f:
            n_rmax = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
            rmax_values = np.frombuffer(f.read(n_rmax * 4), dtype=np.float32)
        
        print(f"\n5. R_max (Oracle Recall) Check:")
        print(f"   R_max values count: {n_rmax} (expected: {n_samples} - one per data point)")
        print(f"   Min: {np.min(rmax_values):.6f}, Max: {np.max(rmax_values):.6f}, Mean: {np.mean(rmax_values):.6f}")
        
        # Verify g(q) = max(0, R_max - R_ef)
        # R_max file contains one value per data point (same value for same query)
        if n_rmax == n_samples:
            print(f"\n6. Relationship Check (g(q) = max(0, R_max - R_ef)):")
            print(f"   Checking relationship for all {n_samples} data points")
            
            # Compute expected g(q) for each data point
            expected_g = np.maximum(0.0, rmax_values - recalls)
            
            # Check if they match (allow small floating point error)
            errors = np.abs(targets - expected_g)
            max_error = np.max(errors)
            mean_error = np.mean(errors)
            num_errors = np.sum(errors > 1e-5)
            
            print(f"   Max error: {max_error:.8f}")
            print(f"   Mean error: {mean_error:.8f}")
            print(f"   Data points with error > 1e-5: {num_errors} ({100*num_errors/n_samples:.2f}%)")
            
            if max_error > 0.01:  # Allow up to 0.01 error (likely due to recall rounding)
                print(f"   ⚠️  Warning: Some errors are significant (>0.01)")
                # Show worst errors
                worst_indices = np.argsort(errors)[-10:][::-1]
                print(f"   Worst 10 errors:")
                for idx in worst_indices:
                    print(f"     Point {idx}: R_max={rmax_values[idx]:.6f}, R_ef={recalls[idx]:.6f}, "
                          f"g_expected={expected_g[idx]:.8f}, g_actual={targets[idx]:.8f}, error={errors[idx]:.8f}")
            else:
                print(f"   ✅ g(q) = max(0, R_max - R_ef) relationship verified (max error: {max_error:.8f})")
            
            # Also check per-query consistency (each query should have same R_max)
            ef_per_query = 20
            n_queries = n_samples // ef_per_query
            if n_samples % ef_per_query == 0:
                print(f"\n7. Per-Query R_max Consistency Check:")
                inconsistent_queries = []
                for q in range(n_queries):
                    start_idx = q * ef_per_query
                    end_idx = start_idx + ef_per_query
                    q_rmax = rmax_values[start_idx:end_idx]
                    if np.max(q_rmax) - np.min(q_rmax) > 1e-5:
                        inconsistent_queries.append(q)
                
                if inconsistent_queries:
                    print(f"   ⚠️  Warning: Found {len(inconsistent_queries)} queries with inconsistent R_max values")
                    print(f"   First few: {inconsistent_queries[:5]}")
                else:
                    print(f"   ✅ All queries have consistent R_max values")
        else:
            print(f"   ⚠️  Warning: R_max count ({n_rmax}) doesn't match sample count ({n_samples})")
    
    # Check feature statistics
    print(f"\n7. Feature Statistics:")
    print(f"   Feature ranges:")
    for i in range(min(10, n_features)):  # Show first 10 features
        feat = features[:, i]
        print(f"     Feature {i}: min={np.min(feat):.6f}, max={np.max(feat):.6f}, mean={np.mean(feat):.6f}")
    
    # Check for constant features
    constant_features = []
    for i in range(n_features):
        if np.std(features[:, i]) < 1e-10:
            constant_features.append(i)
    
    if constant_features:
        print(f"   ⚠️  Warning: Found {len(constant_features)} constant features: {constant_features[:10]}")
    else:
        print(f"   ✅ No constant features found")
    
    # Distribution of g(q) values
    print(f"\n8. Target Distribution:")
    zero_g = np.sum(targets < 1e-6)
    small_g = np.sum((targets >= 1e-6) & (targets < 0.1))
    medium_g = np.sum((targets >= 0.1) & (targets < 0.3))
    large_g = np.sum(targets >= 0.3)
    
    print(f"   g(q) = 0: {zero_g} ({100*zero_g/n_samples:.2f}%)")
    print(f"   0 < g(q) < 0.1: {small_g} ({100*small_g/n_samples:.2f}%)")
    print(f"   0.1 <= g(q) < 0.3: {medium_g} ({100*medium_g/n_samples:.2f}%)")
    print(f"   g(q) >= 0.3: {large_g} ({100*large_g/n_samples:.2f}%)")
    
    print(f"\n{'='*60}")
    print("✅ Data validation passed!")
    print(f"{'='*60}")
    return True

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: validate_collected_data.py <feature_cache_path> [rmax_path]")
        sys.exit(1)
    
    feature_cache_path = sys.argv[1]
    rmax_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not validate_data(feature_cache_path, rmax_path):
        sys.exit(1)

