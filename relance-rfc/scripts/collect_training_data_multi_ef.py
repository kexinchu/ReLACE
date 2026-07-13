#!/usr/bin/env python3
"""
Collect training data with multiple efSearch values.
For each query, collect data with efSearch from 100-2000 (step 100), 20 different efSearch values.
Compute g(q) = max(0, R_max(q) - R_ef(q)) where R_max is oracle recall (maximum recall at efSearch=2000).

Features collected (trace-only), 17 in total:
  Index: nef, nstep, ninsert, ndis
  Distance: dclosest, dfurthest, avg, var, p10, p20, p30, p40, p50, p60, p70, p80, p90
All features are from one execution of q under the serving budget b0 with constant bookkeeping per expansion.
"""

import subprocess
import sys
import os
import struct
import numpy as np

def main():
    if len(sys.argv) < 7:
        print("Usage: collect_training_data_multi_ef.py <index_path> <train_query_path> <train_gt_path> <output_path> <K> <num_queries>")
        sys.exit(1)
    
    index_path = sys.argv[1]
    train_query_path = sys.argv[2]
    train_gt_path = sys.argv[3]
    output_path = sys.argv[4]
    k = int(sys.argv[5])
    num_queries = int(sys.argv[6])
    
    # efSearch values: 100, 200, 300, ..., 2000 (20 values)
    ef_values = list(range(100, 2100, 100))
    
    print(f"Collecting training data for {num_queries} queries")
    print(f"efSearch values: {ef_values}")
    print(f"Total data points per query: {len(ef_values)}")
    print(f"Total data points: {num_queries * len(ef_values)}")
    print()
    
    # First, compute oracle recall (R_max) for each query using efSearch=2000
    print("Step 1: Computing oracle recall (R_max) for each query using efSearch=2000...")
    oracle_recalls = {}
    
    # Use test_hardness_predictor_tree to extract features and recalls for each efSearch
    # We'll need to call it multiple times with different efSearch values
    
    # For now, we'll create a C++ program to do this efficiently
    # But we can also use Python to orchestrate multiple calls
    
    print("\nNote: This script needs to be integrated with C++ data collection code.")
    print("Please use the C++ test_hardness_predictor_tree program with mode='collect_multi_ef'")
    print("or modify test_hardness_predictor_tree.cc to support collecting data with multiple efSearch values.")

if __name__ == '__main__':
    main()

