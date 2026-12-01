# Native build entry points

Run all commands from the repository root on Linux with GCC supporting C++20,
CMake 3.13 or newer, and OpenMP. The existing CMake files use GCC-specific flags and
`-march=native`; compile on the machine where the binaries will run. Python and
model packages are not required for the native correctness tests.

## Current runtime and baseline

```bash
JOBS=4 bash scripts/build.sh
```

| Executable | Purpose |
| --- | --- |
| `relance/build/test/test_ours` | Current runtime; also used by the published selectivity runner |
| `NGFix/build/test/test_ngfix_online_rebuild_v2` | Periodic-repair baseline used by the fairness runner |
| `NGFix/build/test/bench_search_reuse` | Search-reuse microbenchmark; requires graph and query inputs |
| `relance/build/test/test_repair_candidates` | Synthetic tests for repair candidates, changed adjacency, deletion, cache eviction, and fallback |
| `NGFix/build/test/test_search_reuse` | Synthetic tests for continuation, seed validation, distance budgets, and stale state |

`relance/ourslib/utils/repair_candidates.h` depends on
`NGFix/ngfixlib/search/bounded_reuse.h`. Both source trees are required.
The build script runs only synthetic tests and the runtime help command;
large-data experiments need separately prepared indexes, vectors, GT and models.
Passing these tests does not validate paper-scale recall or latency results.

## Additional NGFix experiment targets

After configuring NGFix, build individual targets as needed:

```bash
cmake --build NGFix/build --parallel 4 --target \
  search_hnsw_ngfix_perquery repair_ngfix_queries \
  bench_repair_compute bench_ngfix_sequential bench_search_repair_interfere \
  bench_edge_coverage bench_knn_continue bench_knn_methods bench_knn_bitmap bench_knn_ood
```

The corresponding source files are in `NGFix/test/`. Their input paths and
parameters must match the experiment being reproduced. Several legacy targets
remain available; their presence does not identify them as the canonical entry
point for the current paper.

## Earlier runtime variant

`relance-rfc/` remains available for scripts or recorded experiments that
explicitly select it. It is not the default build for the current runtime.

```bash
cmake -S relance-rfc -B relance-rfc/build -DCMAKE_BUILD_TYPE=Release
cmake --build relance-rfc/build --target test_ours --parallel 4
```

Do not substitute one variant's binary for the other when reproducing a
recorded experiment. External DiskANN and RoarGraph builds have their own
instructions in `baselines/`.
