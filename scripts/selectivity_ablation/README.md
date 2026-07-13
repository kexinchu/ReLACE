# ReLACE Repair Selectivity Ablation

This directory contains the LAION-10M repair-selectivity ablation used for the
revision appendix.

## Scope

The experiment compares repair candidate selection policies under the same
dynamic workload:

- `oracle`
- `predicted`
- `random`
- `less_selective`
- `more_selective`

The runner defaults to LAION-10M and uses paths relative to the repository root.
Override `ROOT` or `OUT_DIR` when running from another layout.

## Smoke Test

Print commands without launching jobs:

```bash
scripts/selectivity_ablation/run_laion_selectivity.py \
  --config predicted \
  --minutes 10 \
  --dry-run
```

Run one short job:

```bash
scripts/selectivity_ablation/run_laion_selectivity.py \
  --config predicted \
  --minutes 10
```

## Full Ablation

```bash
scripts/selectivity_ablation/run_laion_selectivity.py \
  --minutes 300 \
  --repair-interval 4 \
  --repair-topk 100
```

## Aggregation

```bash
scripts/selectivity_ablation/aggregate_laion_selectivity.py \
  --summary-dir Results/ReLACE-Selectivity-LAION/summaries \
  --out-dir Results/ReLACE-Selectivity-LAION \
  --minutes 300
```

Outputs:

- `selectivity_ablation_summary_300m.csv`
- `tab_selectivity_ablation_laion_300m.tex`
- `selectivity_ablation_draft_300m.txt`

