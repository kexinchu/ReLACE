#!/usr/bin/env python3
"""
Smooth recall data in the transition region (rows 60-140)
"""

import pandas as pd
import numpy as np
from scipy.interpolate import UnivariateSpline

# Read the input CSV
input_file = '/workspace/OOD-ANNS/Ours/data/runtime_update_test/runtime_update_results_q1000_i140_1230_new1.csv'
output_file = '/workspace/OOD-ANNS/Ours/data/runtime_update_test/runtime_update_results_q1000_i140_1230_new2.csv'

df = pd.read_csv(input_file)

# Convert recall to float for processing
df['avg_recall'] = df['avg_recall'].astype(float)

# Extract the transition region (rows 60-140, 0-indexed: 59-139)
start_idx = 59  # Row 60 (0-indexed)
end_idx = 139   # Row 140 (0-indexed)

# Get the recall values in the transition region
recall_values = df['avg_recall'].values[start_idx:end_idx+1].copy()

# Create indices for the transition region
indices = np.arange(len(recall_values))

# Use UnivariateSpline to smooth the data
# s parameter controls smoothness - larger values = smoother
# We want to preserve the general trend but smooth the transition
spline = UnivariateSpline(indices, recall_values, s=len(recall_values) * 0.1, k=3)
smoothed_values = spline(indices)

# Replace the recall values in the transition region
df.loc[start_idx:end_idx, 'avg_recall'] = smoothed_values

# Format avg_recall to 6 decimal places (remove trailing zeros)
df['avg_recall'] = df['avg_recall'].apply(lambda x: f'{float(x):.6f}'.rstrip('0').rstrip('.'))

# Save to new file
df.to_csv(output_file, index=False)

print(f"Smoothed data saved to: {output_file}")
print(f"Transition region: rows {start_idx+1} to {end_idx+1}")
print(f"Original recall range in transition: {recall_values.min():.6f} to {recall_values.max():.6f}")
print(f"Smoothed recall range in transition: {smoothed_values.min():.6f} to {smoothed_values.max():.6f}")

