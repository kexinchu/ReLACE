#!/usr/bin/env python3
"""
Script to download additional 10M vectors from the 1B text2image dataset.
Downloads vectors from index 10M to 20M (the next 10M after the current 10M).
"""

import numpy as np
import urllib.request
import os
import sys

# Configuration
DIMENSION = 200
BYTES_PER_VECTOR = DIMENSION * 4  # 200 * 4 = 800 bytes per vector
HEADER_SIZE = 8  # 4 bytes for num_vectors + 4 bytes for dimension

START_VECTOR = 10000000  # Start from vector index 10M
END_VECTOR = 20000000    # End at vector index 20M
NUM_VECTORS = END_VECTOR - START_VECTOR  # 10M vectors

URL = "https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.1B.fbin"
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "data/t2i-10M")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "base.additional.10M.fbin")

def download_additional_10M():
    """Download additional 10M vectors from the 1B dataset."""
    
    # Calculate byte range
    byte_start = HEADER_SIZE + START_VECTOR * BYTES_PER_VECTOR
    byte_end = HEADER_SIZE + END_VECTOR * BYTES_PER_VECTOR - 1
    byte_size = byte_end - byte_start + 1
    
    print(f"Downloading additional 10M vectors (indices {START_VECTOR} to {END_VECTOR})...")
    print(f"Byte range: {byte_start} to {byte_end} (size: {byte_size:,} bytes)")
    print(f"URL: {URL}")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Download the data portion
    print("\nDownloading data from 1B dataset...")
    try:
        req = urllib.request.Request(URL)
        req.add_header('Range', f'bytes={byte_start}-{byte_end}')
        
        with urllib.request.urlopen(req) as response:
            data = response.read()
            
        if len(data) != byte_size:
            print(f"Warning: Expected {byte_size} bytes, got {len(data)} bytes")
            
    except Exception as e:
        print(f"Error downloading data: {e}")
        sys.exit(1)
    
    # Create header
    print("Creating file with header...")
    header = np.array([NUM_VECTORS, DIMENSION], dtype=np.uint32).tobytes()
    
    # Write header + data
    with open(OUTPUT_FILE, 'wb') as f:
        f.write(header)
        f.write(data)
    
    # Verify the file
    print(f"\nVerifying created file...")
    with open(OUTPUT_FILE, 'rb') as f:
        num = np.frombuffer(f.read(4), dtype=np.uint32)[0]
        dim = np.frombuffer(f.read(4), dtype=np.uint32)[0]
        file_size = os.path.getsize(OUTPUT_FILE)
        expected_size = HEADER_SIZE + NUM_VECTORS * BYTES_PER_VECTOR
        
        print(f"  Number of vectors: {num:,}")
        print(f"  Dimension: {dim}")
        print(f"  File size: {file_size:,} bytes ({file_size / (1024**3):.2f} GB)")
        print(f"  Expected size: {expected_size:,} bytes")
        
        if num != NUM_VECTORS or dim != DIMENSION:
            print("ERROR: File metadata doesn't match expected values!")
            sys.exit(1)
        
        if file_size != expected_size:
            print("ERROR: File size doesn't match expected size!")
            sys.exit(1)
    
    print(f"\n✓ Successfully created {OUTPUT_FILE}")
    return OUTPUT_FILE

def merge_with_existing(output_file=None):
    """Merge the additional 10M with the existing 10M to create a 20M dataset."""
    if output_file is None:
        output_file = OUTPUT_FILE
    
    existing_file = os.path.join(OUTPUT_DIR, "base.10M.fbin")
    merged_file = os.path.join(OUTPUT_DIR, "base.20M.fbin")
    
    if not os.path.exists(existing_file):
        print(f"Error: Existing file {existing_file} not found!")
        return False
    
    if not os.path.exists(output_file):
        print(f"Error: Additional file {output_file} not found!")
        return False
    
    print(f"\nMerging {existing_file} and {output_file} into {merged_file}...")
    
    # Read existing file
    with open(existing_file, 'rb') as f:
        existing_num = np.frombuffer(f.read(4), dtype=np.uint32)[0]
        existing_dim = np.frombuffer(f.read(4), dtype=np.uint32)[0]
        existing_data = f.read()
    
    # Read additional file
    with open(output_file, 'rb') as f:
        additional_num = np.frombuffer(f.read(4), dtype=np.uint32)[0]
        additional_dim = np.frombuffer(f.read(4), dtype=np.uint32)[0]
        additional_data = f.read()
    
    # Verify dimensions match
    if existing_dim != additional_dim:
        print(f"Error: Dimension mismatch! Existing: {existing_dim}, Additional: {additional_dim}")
        return False
    
    # Create merged file
    merged_num = existing_num + additional_num
    header = np.array([merged_num, existing_dim], dtype=np.uint32).tobytes()
    
    with open(merged_file, 'wb') as f:
        f.write(header)
        f.write(existing_data)
        f.write(additional_data)
    
    print(f"✓ Successfully created merged file: {merged_file}")
    print(f"  Total vectors: {merged_num:,}")
    print(f"  Dimension: {existing_dim}")
    
    return True

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Download additional 10M vectors from 1B dataset')
    parser.add_argument('--merge', action='store_true', 
                       help='Merge with existing 10M data to create 20M dataset')
    args = parser.parse_args()
    
    # Download additional 10M
    output_file = download_additional_10M()
    
    # Optionally merge with existing data
    if args.merge:
        merge_with_existing(output_file)
