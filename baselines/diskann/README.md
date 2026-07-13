# DiskANN Baseline

The full DiskANN repository is an external dependency and should not be
committed into this repository. The revision experiments used a local checkout
at:

```text
/path/to/DiskANN
```

Upstream used during cleanup:

```text
remote: https://github.com/matchyc/DiskANN.git
base commit: 77a36ae1eebe7fe60eca82466cb9d30e9a1b319b
```

## Contents

- `patches/diskann_tracked_changes.patch`: tracked-code changes against the
  local DiskANN checkout.
- `files/`: added files that are untracked in the third-party repository but
  required by our experiment harness.

Added files:

- `tests/ood_enhance_index.cpp`
- `tests/runtime_update_diskann.cpp`
- `scripts/run_webvid_diskann_ood.sh`

## Apply

From a DiskANN checkout:

```bash
git clone https://github.com/matchyc/DiskANN.git DiskANN
cd DiskANN
git checkout 77a36ae1eebe7fe60eca82466cb9d30e9a1b319b
git apply /path/to/OOD-ANNS/baselines/diskann/patches/diskann_tracked_changes.patch
cp -r /path/to/OOD-ANNS/baselines/diskann/files/* .
```

Then build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The patch adds these evaluation binaries:

- `build/tests/ood_enhance_index`
- `build/tests/runtime_update_diskann`

## Data Inputs

Use the same dataset files prepared for the main artifact. The harness expects:

- base vectors in DiskANN `.bin`/`.fbin`-compatible float format;
- OOD query vectors;
- ground-truth ids;
- additional vectors distinct from the base set for runtime inserts;
- a writable path for a DiskANN in-memory index.

The runtime harness assigns 1-indexed DiskANN tags to base vectors, so recall is
computed against 0-indexed GT ids by comparing `tag - 1`.

## OOD Enhancement Example

Use this for the static OOD-DiskANN-style post-build enhancement:

```bash
./build/tests/ood_enhance_index \
  --data_type float \
  --dist_fn mips \
  --index_path_prefix /path/to/diskann_base_index \
  --train_query_file /path/to/query.public.10M.fbin \
  --output_index_prefix /path/to/diskann_ood_index \
  --R 64 \
  --L 100 \
  --num_threads 64
```

## Runtime Update Example

This binary evaluates DiskANN's dynamic insert/delete behavior without online
NGFix/ReLACE-style repair. If `--diskann_index_path` already exists, it is
loaded; otherwise the binary builds and saves an index there.

```bash
mkdir -p /path/to/results
./build/tests/runtime_update_diskann \
  --base_data_path /path/to/base.10M.fbin \
  --train_query_path /path/to/query.public.10M.fbin \
  --train_gt_path /path/to/query.public.10M.gt100.ibin \
  --additional_vector_path /path/to/base.additional.10M.fbin \
  --diskann_index_path /path/to/diskann_dynamic_index \
  --metric ip_float \
  --result_dir /path/to/results \
  --result_file diskann_runtime_update.csv \
  --K 100 \
  --duration_minutes 300
```

Output CSV columns:

```text
timestamp,query_count,avg_recall,avg_latency_ms,latency_p95_ms,latency_p99_ms,total_searches,total_inserts,successful_inserts,failed_inserts,total_deletes,successful_deletes,failed_deletes,index_size
```

## WebVid Script

The helper script below runs the WebVid-8M DiskANN OOD pipeline used during the
revision. Set `DISKANN_BUILD_TESTS` to the `build/tests` directory of the
patched DiskANN checkout:

```bash
DISKANN_BUILD_TESTS=/path/to/DiskANN/build/tests \
baselines/diskann/scripts/run_webvid_diskann_ood.sh
```

## Reproducibility Caveats

Only the small tracked patch and added harness files are stored here. The full
third-party repository, generated indexes, datasets, and raw result logs are not
vendored.
