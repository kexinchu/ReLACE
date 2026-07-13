#!/bin/bash

# Script to download additional 10M vectors (from index 10M to 20M) from the 1B dataset
# This will create base.additional.10M.fbin

DIMENSION=200
BYTES_PER_VECTOR=$((DIMENSION * 4))  # 200 * 4 = 800 bytes per vector
HEADER_SIZE=8  # 4 bytes for num_vectors + 4 bytes for dimension

# Calculate byte range for vectors 10M to 20M
START_VECTOR=10000000
END_VECTOR=20000000
NUM_VECTORS=$((END_VECTOR - START_VECTOR))  # 10M

# Byte offset in the 1B file (skip header + first 10M vectors)
BYTE_START=$((HEADER_SIZE + START_VECTOR * BYTES_PER_VECTOR))
BYTE_END=$((HEADER_SIZE + END_VECTOR * BYTES_PER_VECTOR - 1))
BYTE_SIZE=$((BYTE_END - BYTE_START + 1))

echo "Downloading additional 10M vectors (indices $START_VECTOR to $END_VECTOR)..."
echo "Byte range: $BYTE_START to $BYTE_END (size: $BYTE_SIZE bytes)"

OUTPUT_DIR="${OUTPUT_DIR:-data/t2i-10M}"
OUTPUT_FILE="${OUTPUT_DIR}/base.additional.10M.fbin"
URL="https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.1B.fbin"

# Create output directory if it doesn't exist
mkdir -p "${OUTPUT_DIR}"

# Download the data portion (without header)
echo "Downloading data from 1B dataset..."
curl -r ${BYTE_START}-${BYTE_END} -o "${OUTPUT_FILE}.tmp" "${URL}"

if [ $? -ne 0 ]; then
    echo "Error: Failed to download data"
    exit 1
fi

# Add the header with correct metadata
echo "Adding header with metadata..."
python3 << EOF
import numpy as np
import os

# Read the downloaded data
with open("${OUTPUT_FILE}.tmp", "rb") as f:
    data = f.read()

# Create header
num_vectors = ${NUM_VECTORS}
dimension = ${DIMENSION}
header = np.array([num_vectors, dimension], dtype=np.uint32).tobytes()

# Write header + data
with open("${OUTPUT_FILE}", "wb") as f:
    f.write(header)
    f.write(data)

print(f"Created ${OUTPUT_FILE} with {num_vectors} vectors of dimension {dimension}")
EOF

# Remove temporary file
rm -f "${OUTPUT_FILE}.tmp"

echo "Successfully created ${OUTPUT_FILE}"
echo "File size: $(du -h ${OUTPUT_FILE} | cut -f1)"
