#!/usr/bin/env python3
"""
Generate feature metadata JSON file for collected training data.
This script creates a .metadata.json file that describes what each feature column represents.
"""

import json
import sys
import os

def generate_metadata(output_path):
    """Generate feature metadata JSON file."""
    
    metadata = {
        "n_features": 13,
        "feature_names": [
            "nef", "ndis", "nstep", "ninsert", "nexpand",
            "dclosest", "dfurthest", "davg", "dvar", "dp25", "dp50", "dp75",
            "d_k"
        ],
        "feature_descriptions": {
            "0": "nef - Size of search budgets (efSearch)",
            "1": "ndis - Number of distance computations",
            "2": "nstep - Search steps",
            "3": "ninsert - Number of updates in the NN result set",
            "4": "nexpand - Nodes popped from candidate PQ and neighbors visited",
            "5": "dclosest - Distance of current closest NN",
            "6": "dfurthest - Distance of current furthest NN",
            "7": "davg - Average of distances of the current NN",
            "8": "dvar - Variance of distances of the current NN",
            "9": "dp25 - 25th percentile of distances of current NN",
            "10": "dp50 - 50th percentile of distances of current NN",
            "11": "dp75 - 75th percentile of distances of current NN",
            "12": "d_k - Distance change in last windows (convergence)"
        },
        "target_description": "g(q) = max(0, R_max(q) - R_ef(q)) - Expected benefit of repair (how much recall can be improved)",
        "recall_description": "R_ef(q) - Recall@k at current efSearch value",
        "data_format": {
            "file_type": "binary",
            "header": "8 bytes (n_samples: uint64) + 8 bytes (n_features: uint64)",
            "data": "n_samples × n_features × 4 bytes (float32 features) + n_samples × 4 bytes (float32 targets) + n_samples × 4 bytes (float32 recalls)",
            "endianness": "little-endian"
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✅ Generated feature metadata: {output_path}")
    return metadata

def main():
    if len(sys.argv) < 2:
        print("Usage: generate_feature_metadata.py <feature_cache_path>")
        print("  This will create <feature_cache_path>.metadata.json")
        sys.exit(1)
    
    feature_cache_path = sys.argv[1]
    metadata_path = feature_cache_path + ".metadata.json"
    
    if os.path.exists(metadata_path):
        print(f"⚠️  Metadata file already exists: {metadata_path}")
        # In non-interactive mode, skip if exists (can be overridden with --force)
        if '--force' not in sys.argv:
            print("Skipping (use --force to overwrite)...")
            return
    
    metadata = generate_metadata(metadata_path)
    
    print(f"\nFeature metadata summary:")
    print(f"  Total features: {metadata['n_features']}")
    print(f"  Feature names: {', '.join(metadata['feature_names'][:5])}...")
    print(f"\nView full metadata:")
    print(f"  cat {metadata_path}")

if __name__ == '__main__':
    main()

