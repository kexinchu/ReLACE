# Commit Plan

This file records the intended GitHub-facing cleanup for the revision artifact.
See `artifact/DESIGN_STATUS.md` for the paper-vs-legacy design classification.

## Commit A: Core Experiment Support

Include source changes needed by the fairness and selectivity experiments:

- `relance/ourslib/main.cc`
- `relance/ourslib/graph/hnsw_ours.h`
- `relance/ourslib/utils/fairness_stats.h`
- `relance/test/CMakeLists.txt`
- `relance-rfc/**` if we want to expose the retained RFC/model-collection
  experimental branch; document it as non-default.
- `NGFix/ngfixlib/graph/hnsw_ngfix.h`
- `NGFix/test/CMakeLists.txt`
- `NGFix/test/tools/data_loader.h`
- `NGFix/test/test_ngfix_online_rebuild_v2.cc`

Review unrelated local edits before staging:

- `Models/scripts/test_models_efficiency.py`
- `relance-rl/**` (obsolete RL/bandit prototype; moved to `__old/`)
- `relance-1227/**` (old snapshot; moved to `__old/`)
- figure notebooks/PDFs under `relance/pictures/`

## Commit B: Reproduction Scripts

Include:

- `scripts/ngfix_fairness/`
- `scripts/selectivity_ablation/`
- `baselines/`

Do not include:

- `scripts/**/__pycache__/`
- local absolute-path logs or PID files

## Commit C: Curated Results

Include only small final summaries and tables:

- `artifact/results/ngfix_fairness/`
- `artifact/results/selectivity_ablation/`
- `artifact/results/controller_repro/`
- `Results/ReLACE-Controller/` may be kept if the paper still reads from it.

Do not include raw logs, launch metadata, or per-minute traces unless preparing
an external artifact archive.

## Never Commit

- `data/`
- `Models/model_path/`
- `**/build/`
- `**/__pycache__/`
- `*.index`, `*.bin`, `*.fbin`
- `*.out`, `nohup*`, `*.pid`, `*.log`
- full third-party RoarGraph or DiskANN repositories
- obsolete ReLACE variants archived under `__old/`, especially
  `relance-rl/` and `relance-1227/`

Large external artifacts should be documented with download/preparation
instructions or uploaded to an artifact host, not tracked by Git.
