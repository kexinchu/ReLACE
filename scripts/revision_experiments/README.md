# Revision experiments

These are historical experiment protocols. Consult `docs/PAPER_MAP.md` before
associating their outputs with the current paper. In particular, the component
runner uses 950 searches/s, 50 inserts/s and no deletes; this differs from the
latest default workload. CPU affinity settings assume the original large server
and must be adjusted explicitly for other hosts.

This directory is the reproducible entry point for the three requested revision
experiments. Raw runs belong under `Results/Revision-Experiments/raw/`; normalized
CSVs and figures belong under `processed/` and `figures/`. Smoke runs are kept in
separate directories and must not be used as paper measurements.

Before any long run, validate binary availability and binary-file headers:

```bash
python3 scripts/revision_experiments/preflight.py
```

Capture a machine/software snapshot near the start and end of formal runs:

```bash
python3 scripts/revision_experiments/capture_environment.py \
  --output Results/Revision-Experiments/manifests/formal-environment-start.json
```

## Resource wrapper

Run every measured binary through `monitor_run.py` so CPU and resident-memory
measurements cover the full process tree:

```bash
python3 scripts/revision_experiments/monitor_run.py \
  --samples Results/Revision-Experiments/raw/RUN.resource.csv \
  --summary Results/Revision-Experiments/raw/RUN.resource.json \
  -- taskset -c 32-47 BINARY ARGS...
```

Use a dedicated CPU set and run configurations serially on the shared host.
Record other active workloads before each formal run. Each binary's structured
summary remains authoritative for recall, query latency, goodput, and measured
maintenance busy time; the wrapper is authoritative for total CPU and RSS.
Long runners refuse both completed and partial output directories by default.
After inspecting a stopped run, use `--resume` to skip only configurations that
already contain both a successful binary summary and resource summary (plus the
correctness file for Experiment 3). Partial directories are never auto-merged.

## Experiment 1

The runner uses LAION-10M and interprets 1,000 offered operations/s with a 95:5
read/write ratio as 950 searches/s plus 50 inserts/s. It runs the five real
component modes serially and refuses to aggregate failed runs.

The keep-up verdict uses total completed searches plus successful updates and a
predeclared 99% offered-attainment threshold. Exact generated, completed, and
dropped counts are retained in the output table so boundary truncation remains
visible. Run it with:

```bash
python3 scripts/revision_experiments/run_exp1.py --minutes 30 --cpu-set 32-63
python3 scripts/revision_experiments/validate_exp1.py \
  --raw Results/Revision-Experiments/raw/exp1-formal --minutes 30 \
  --output Results/Revision-Experiments/validation/exp1-formal.json
python3 scripts/revision_experiments/analyze_exp1.py \
  --input Results/Revision-Experiments/processed/exp1-formal.csv \
  --out-dir Results/Revision-Experiments/tables/exp1-formal
```

For a non-paper smoke matrix, explicitly shorten both measurement and warm-up:

```bash
python3 scripts/revision_experiments/run_exp1.py --label smoke --minutes 1 --warmup-seconds 1
```

## Plotting

```bash
python3 scripts/revision_experiments/plot_results.py \
  --exp1 Results/Revision-Experiments/processed/exp1.csv \
  --exp2 Results/Revision-Experiments/processed/exp2.csv \
  --exp3 Results/Revision-Experiments/processed/exp3.csv \
  --out-dir Results/Revision-Experiments/figures
```

The frontier plots compute Pareto points from measured operating points instead
of connecting points in parameter order.

For a self-contained, paper-facing Experiment 2 figure whose Table 5 fairness
sweep measurements are embedded directly in the plotting source (no CSV input),
run:

```bash
python3 scripts/revision_experiments/plot_exp2_pareto_embedded.py
```

The embedded numbers come from `artifact/results/ngfix_fairness/` (the historical
source formerly referred to as Table 5), not from the later revision formal exp2 matrix.
The script writes three independent dataset PDFs at size `(6.4*0.6, 4.8*0.6)`
with 12 pt fonts, plus a separate one-row three-column legend PDF.  Marker
color encodes foreground P99 latency; starred points are the Table 5 aliases.
Its `TABLE5_POINTS` mapping is the single place to adjust `ReLACE`,
`NGFix-C`, and `NGFix-L`.

After raw runs finish, one command performs preflight, aggregation, validation,
plotting, table generation, and writes SHA-256 checksums for every deliverable.
Only after all timed measurements have ended, it also computes full SHA-256
hashes for every unique index, query, GT, additional-vector, and model input;
the fast preflight uses sampled fingerprints so it does not perturb live runs.
It also archives the measured binaries, a tracked-source patch, and complete
copies of the experiment drivers and modified implementation sources under
`Results/Revision-Experiments/source/LABEL/`.  The full copies are required
because a Git patch alone cannot preserve scripts that were untracked when the
measurements were launched.

```bash
python3 scripts/revision_experiments/finalize.py \
  --label formal --minutes 30 \
  --experiment exp1 --experiment exp2 --experiment exp3
```

Use the individual runners above and below for new runs. Historical unattended
recovery wrappers are not part of the public entry points.

## Experiment 2

Four maintenance intensities per method and dataset are run serially. The
resource-quality frontier uses a fixed vector set and 1,000 searches/s, so the
same exhaustive static GT remains exact for both methods. The old scripts refer
to unavailable method-specific updated-GT artifacts; they are not silently
approximated with stale labels after random online insertions.

Both methods also load the same physical initial-index file for every dataset.
This is especially important for WebVid: the separate
`webvid8M_HNSW_NGFix.index` artifact is already graph-modified and is therefore
excluded from the comparison. `preflight.py` fails unless the two configured
initial-index paths and sampled fingerprints agree.

`maintenance_budget_core_s_per_s` is accumulated from per-thread CPU time, not
wall time: sleeping and lock-wait time are excluded, concurrent worker CPU
times are summed, and NGFix's OpenMP graph scans are timed once per participating
thread. This makes the frontier's x-axis an observed maintenance CPU budget.

```bash
python3 scripts/revision_experiments/run_exp2.py --minutes 30 --label formal
python3 scripts/revision_experiments/validate_exp2.py \
  --input Results/Revision-Experiments/processed/exp2-formal.csv \
  --output Results/Revision-Experiments/validation/exp2-formal.json
python3 scripts/revision_experiments/select_operating_points.py \
  --input Results/Revision-Experiments/processed/exp2-formal.csv \
  --out-dir Results/Revision-Experiments/tables/exp2-formal
```

## Experiment 3

The stress runner covers 1,000/2,000 offered ops/s, 5/10/15/25% writes, and
baseline/full/repair-only modes. Writes are split 90:10 between insert and
logical delete; repair and cleanup execute concurrently in their enabled modes.

```bash
python3 scripts/revision_experiments/run_exp3.py --minutes 30 --label formal
python3 scripts/revision_experiments/validate_exp3.py \
  --input Results/Revision-Experiments/processed/exp3-formal.csv \
  --out-dir Results/Revision-Experiments/tables/exp3-formal
```

Lock-wait, lazy-retirement/pending-edge backlog, graph-integrity, deleted-result,
ID-reuse, measured stall, and mutation fields are emitted by the instrumented
binary. The queued smoke run must pass before the formal stress matrix starts.
The implementation uses a one-second access grace period plus per-node locking
for physical reclamation; it must not be labeled as formal EBR/QSBR.
During the timed window, Baseline and Repair-only use logical flag-only deletion
while Full ReLACE performs physical reclamation.  The plotted
`max_retired_object_backlog` counts tombstoned objects awaiting physical
reclamation, so it remains meaningful for flag-only modes.  After timing ends,
all modes perform a deterministic adjacency purge before the correctness scan;
that post-run validation work is excluded from foreground latency and throughput.

## Throughput and worker-scaling supplement

The minimum supplement adds the missing trace-only offered-load measurements
and independent 16/32-worker measurements.  Its 48-worker points reuse the
matching Experiment 3 formal configurations:

```bash
python3 scripts/revision_experiments/run_exp4_minimal.py \
  --label supplement-formal --minutes 30 --warmup-seconds 60
python3 scripts/revision_experiments/plot_throughput_scaling_embedded.py
```

The legacy plotting script keeps the paper-facing worker-scaling values in
`DATA` and regenerates only that figure.  The former two-point offered-load
PDF remains a preliminary artifact and is superseded by the fixed-worker
formal curve below.

## Fixed-worker offered-load sweep

The paper-facing saturation curve fixes LAION-10M, 32 foreground workers, and
10% writes while sweeping 600--2,000 offered ops/s.  The completed 2,000 ops/s
rows from the worker-scaling experiment are reused; the runner executes the 21
remaining curve measurements plus six 1,600 ops/s write-mix measurements:

```bash
python3 scripts/revision_experiments/run_offered_load_sweep.py \
  --label formal --minutes 30 --warmup-seconds 60
python3 scripts/revision_experiments/analyze_offered_load_sweep.py \
  --input Results/Revision-Experiments/processed/offered-load-formal.csv \
  --figure-dir Results/Revision-Experiments/figures \
  --table-dir Results/Revision-Experiments/tables/offered-load-formal
```

The analyzer enforces the 8-load x 3-mode main factorial, the 3-write-mix x
3-mode stress factorial, fixed worker count, operation accounting, and all five
correctness counters before producing the curve and exact-value table.
