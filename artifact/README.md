# ReLACE Revision Artifact

This directory contains the small, version-control-friendly files needed to
reproduce and audit the revision experiments. Large datasets, trained models,
index files, build outputs, logs, and per-minute traces are intentionally not
stored here.

## Directory Layout

- `results/ngfix_fairness/`: matched operating point summaries and LaTeX tables
  for the ReLACE vs. NGFix fairness experiment.
- `results/selectivity_ablation/`: LAION-10M repair selectivity ablation summary,
  LaTeX table, and draft text.
- `results/controller_repro/`: controller/maintenance reproducibility table and
  notes.
- `manifests/`: generated local manifests used during artifact cleanup.

## Reproducing Experiments

The scripts live in the repository-level `scripts/` directory:

- NGFix fairness:
  - `scripts/ngfix_fairness/run_targeted_ngfix.py`
  - `scripts/ngfix_fairness/monitor_targeted.py`
  - `scripts/ngfix_fairness/aggregate_fairness.py`
- Repair selectivity ablation:
  - `scripts/selectivity_ablation/run_laion_selectivity.py`
  - `scripts/selectivity_ablation/aggregate_laion_selectivity.py`

These scripts assume local dataset/model paths under `data/` and
`Models/model_path/`. Those directories are external artifacts and are not
tracked by Git.

## Third-Party Baselines

Baseline-specific modifications for RoarGraph and DiskANN are stored under
`baselines/` as patches and small added source files. Do not vendor the full
third-party repositories into this repository.

