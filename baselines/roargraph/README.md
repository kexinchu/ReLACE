# RoarGraph Baseline

The full RoarGraph repository is an external dependency and should not be
committed into this repository. The revision experiments used a local checkout
at:

```text
/path/to/RoarGraph
```

Upstream used during cleanup:

```text
remote: https://github.com/matchyc/RoarGraph.git
base commit: 7c9ef95dcb9b1022a2e3b8dfee55409ad73c605e
```

## Contents

- `patches/roargraph_tracked_changes.patch`: tracked-code changes against the
  local RoarGraph checkout.
- `files/`: added files that are untracked in the third-party repository but
  required by our experiment harness.

Added files:

- `tests/test_runtime_roargraph.cpp`
- `tests/test_static_search.cpp`
- `download_additional_10M.py`
- `download_additional_10M.sh`
- `DOWNLOAD_ADDITIONAL_10M.md`

## Apply

From a RoarGraph checkout. Use a recursive clone, or initialize submodules
before configuring; RoarGraph's top-level CMake expects `thirdparty/DiskANN`
and `thirdparty/robin-map`.

```bash
git clone --recursive https://github.com/matchyc/RoarGraph.git RoarGraph
cd RoarGraph
git checkout 7c9ef95dcb9b1022a2e3b8dfee55409ad73c605e
git submodule update --init --recursive
git apply /path/to/OOD-ANNS/baselines/roargraph/patches/roargraph_tracked_changes.patch
cp -r /path/to/OOD-ANNS/baselines/roargraph/files/* .
```

Then build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The patch adds these evaluation binaries:

- `build/tests/test_static_search`
- `build/tests/test_runtime_roargraph`

## Data Inputs

Use the same dataset files prepared for the main artifact. The harness expects:

- base vectors in RoarGraph-compatible `.fbin`;
- OOD query vectors in `.fbin`;
- ground-truth ids in `.ibin`;
- a prebuilt RoarGraph projection index;
- for runtime update-style experiments, an additional vector file distinct from
  the base set.

The helper scripts for T2I additional vectors default to `data/t2i-10M`, and
can be redirected with:

```bash
OUTPUT_DIR=/path/to/t2i-10M bash download_additional_10M.sh
```

## Static Search Example

```bash
./build/tests/test_static_search \
  --dist ip \
  --base_data_path /path/to/base.10M.fbin \
  --query_path /path/to/query.public.10M.fbin \
  --gt_path /path/to/query.public.10M.gt100.ibin \
  --projection_index_save_path /path/to/roargraph_projection.index \
  --k 100 \
  --evaluation_save_path /path/to/results/roargraph_static.csv
```

Output CSV columns:

```text
ef_search,avg_recall,avg_latency_ms,p50_latency_ms,p95_latency_ms,p99_latency_ms,qps
```

## Runtime Search Example

RoarGraph is static in our evaluation; this runtime binary replays a 5-hour
search workload at 1000 QPS and records per-minute metrics. It does not perform
online inserts/deletes/repair.

```bash
mkdir -p /path/to/results
./build/tests/test_runtime_roargraph \
  --dist ip \
  --base_data_path /path/to/base.10M.fbin \
  --query_path /path/to/query.public.10M.fbin \
  --gt_path /path/to/query.public.10M.gt100.ibin \
  --projection_index_save_path /path/to/roargraph_projection.index \
  --result_dir /path/to/results \
  --result_file runtime_roargraph_results.csv \
  --k 100 \
  --L_pq 1000 \
  --num_threads 8 \
  --duration_minutes 300
```

Output CSV columns:

```text
timestamp,minute,query_count,qps,avg_recall,avg_cmps,avg_latency_ms,p95_latency_ms,p99_latency_ms,total_searches
```

## Reproducibility Caveats

Only the small tracked patch and added harness files are stored here. The full
third-party repository, generated indexes, datasets, and raw result logs are not
vendored.
