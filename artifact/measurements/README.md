# Recorded measurements

`search_reuse/` preserves per-query measured timings, distance counts, evaluated
recall, run manifests and aggregate summaries. `revision/` preserves commands,
run summaries, resource summaries and correctness results from the named formal
runs. These are historical recorded measurements, not newly rerun experiments.

Path-only redaction replaces the repository prefix with `${REPO_ROOT}` and the
Python interpreter with `python3`. Host identity, unrelated process inventories,
and executable inventories are omitted from resource summaries. Timing, recall,
CPU/RSS, load averages, seed and workload values are preserved. The unmodified
original records remain in the local research workspace. Commands are evidence
of the historical configuration and should not be executed verbatim without
expanding `${REPO_ROOT}` and preparing inputs.

These records do not automatically validate the latest manuscript tables.
Consult `docs/PAPER_MAP.md` for the correspondence and outstanding differences.
In particular, timing rounds in the search-reuse benchmark are not independent
random seeds. Resource CPU measures the process tree, while the runtime's
maintenance-CPU field has a different scope; do not interchange them.
