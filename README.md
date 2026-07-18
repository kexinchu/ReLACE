# ReLACE

ReLACE is a runtime maintenance system for large-scale graph-based approximate
nearest-neighbor search (ANNS) under out-of-distribution queries and dynamic
updates. It keeps search quality stable by selectively repairing graph
connectivity while limiting the latency interference caused by background
maintenance.

This repository contains the ReLACE prototype, experiment harnesses, baseline
integration notes, and processed results used by the paper artifact. Large
datasets, generated indexes, and external baseline repositories are intentionally
not vendored.

## Repository Layout

| Path | Contents |
| --- | --- |
| `relance-rfc/` | Current ReLACE implementation and runtime experiment targets. |
| `relance/` | Older implementation snapshot kept for compatibility with existing scripts. |
| `NGFix/` | NGFix-derived implementation and test harnesses used for comparison. |
| `baselines/` | Patches, added harness files, and reproduction notes for third-party baselines such as RoarGraph and DiskANN. |
| `scripts/ngfix_fairness/` | Matched-recall and matched-maintenance-budget fairness experiment harness. |
| `scripts/selectivity_ablation/` | LAION-10M repair-selectivity ablation harness. |
| `Models/` | Lightweight hardness/selectivity predictor training and evaluation code. |
| `Results/` | Processed CSV/PDF results and notebooks used to regenerate paper figures and tables. |
| `data/` | Local dataset/index workspace. This directory is ignored by Git and should be populated by the user. |

## Requirements

The code was developed on Linux with a recent C++ compiler and CMake. The main
native build expects:

- CMake 3.0 or newer
- GCC or Clang with C++20 support
- OpenMP
- Python 3 for experiment orchestration and result aggregation

Python dependencies vary by script. The model utilities list their dependencies
in `Models/requirements.txt`.

## Data

Datasets and generated graph indexes are not included in this repository. The
experiment scripts assume a local `data/` directory with binary vectors,
queries, ground truth, and indexes.

The helper script below downloads/prepares the public vector files used by the
prototype where possible:

```bash
cd relance-rfc
bash prepare_data.sh t2i-10M
bash prepare_data.sh laion-10M
bash prepare_data.sh clip-webvid-2.5M
```

Some experiments also require prebuilt HNSW/NGFix/ReLACE indexes. Those indexes
are large generated artifacts and should be rebuilt locally or obtained from the
artifact bundle.

## Build

Build the current ReLACE prototype from `relance-rfc/`:

```bash
cd relance-rfc
cmake -S . -B build
cmake --build build -j
```

The build uses the in-tree NGFix headers and libraries through relative include
paths. Baselines that live in separate upstream repositories should be cloned
outside this repository and patched as described in `baselines/README.md`.

## Reproducing Key Experiments

### Dynamic Runtime Results

Processed runtime outputs are stored under `Results/Fig6-Dynamic/`. The
corresponding notebooks regenerate the recall and latency figures from CSV
files.

### NGFix Fairness at Matched Operating Points

The matched-recall and matched-budget comparison is orchestrated by:

```bash
scripts/ngfix_fairness/run_targeted_ngfix.py --dataset T2I-10M --stage coarse --run-minutes 60
scripts/ngfix_fairness/aggregate_fairness.py \
  --input Results/NGFix-Fairness/candidate_runs.csv \
  --out-dir Results/NGFix-Fairness
```

See `scripts/ngfix_fairness/README.md` for the full sweep space, targeted
protocol, output schema, and monitor command.

### Repair Selectivity Ablation

The LAION-10M repair-selectivity ablation compares oracle, predicted, random,
less-selective, and more-selective repair candidate policies:

```bash
scripts/selectivity_ablation/run_laion_selectivity.py --minutes 300
scripts/selectivity_ablation/aggregate_laion_selectivity.py \
  --summary-dir Results/ReLACE-Selectivity-LAION/summaries \
  --out-dir Results/ReLACE-Selectivity-LAION \
  --minutes 300
```

See `scripts/selectivity_ablation/README.md` for smoke tests and output files.

### Baseline Integrations

This repository does not vendor full RoarGraph or DiskANN checkouts. To
reconstruct those baselines, follow `baselines/README.md`: clone the upstream
repository, checkout the recorded commit, apply the tracked patch, and copy the
small added harness files from `baselines/<name>/`.

## Results

The `Results/` directory contains processed result files used by the paper:

- dynamic 5-hour runtime comparisons;
- adaptive maintenance ablations;
- thread scaling and write-rate scaling;
- NGFix matched-operating-point fairness results;
- repair-selectivity ablation summaries.

Raw per-run logs and large intermediate files are excluded to keep the
repository lightweight.

## Notes for Artifact Users

- Paths in scripts are intended to be configurable; replace `/path/to/...`
  placeholders with local dataset, index, and baseline checkout locations.
- The `data/` directory is local-only and should not be committed.
- External baseline repositories should remain outside this repository except
  for the documented patches and small harness files.
- Old commit hashes from before the public artifact cleanup are no longer
  stable because the repository history was anonymized.

