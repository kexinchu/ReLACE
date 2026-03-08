#!/usr/bin/env python3
"""Quick check of collected data file."""

import struct
import os
import sys

file_path = sys.argv[1] if len(sys.argv) > 1 else "/workspace/OOD-ANNS/Ours/data/t2i-10M/hardness_features_cache_multi_ef_1M.bin"

if not os.path.exists(file_path):
    print(f"File not found: {file_path}")
    sys.exit(1)

file_size = os.path.getsize(file_path)
print(f"File: {file_path}")
print(f"Size: {file_size / (1024**3):.2f} GB")

try:
    with open(file_path, 'rb') as f:
        n_samples = struct.unpack('Q', f.read(8))[0]
        n_features = struct.unpack('Q', f.read(8))[0]
        
        print(f"Samples: {n_samples:,}")
        print(f"Features: {n_features}")
        
        if n_samples > 0:
            target_samples = 20000000  # 1M queries × 20 efSearch values
            progress = 100.0 * n_samples / target_samples
            print(f"Progress: {progress:.2f}%")
            
            # Estimate remaining time (rough)
            if n_samples >= 1000:
                # Read a few samples to check data integrity
                import numpy as np
                f.seek(16)  # Skip header
                
                # Read first sample
                sample = np.frombuffer(f.read(n_features * 4), dtype=np.float32)
                print(f"First sample features: min={np.min(sample):.6f}, max={np.max(sample):.6f}, mean={np.mean(sample):.6f}")
                
                # Check if we can read targets
                expected_pos = 16 + n_samples * n_features * 4
                f.seek(expected_pos)
                targets = np.frombuffer(f.read(min(1000, n_samples) * 4), dtype=np.float32)
                print(f"First {len(targets)} targets: min={np.min(targets):.6f}, max={np.max(targets):.6f}, mean={np.mean(targets):.6f}")
                
                if np.any(np.isnan(targets)) or np.any(np.isinf(targets)):
                    print("⚠️  Warning: Found NaN/Inf in targets!")
                else:
                    print("✅ No NaN/Inf in targets")
except Exception as e:
    print(f"Error reading file: {e}")

