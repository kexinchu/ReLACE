# Artifact validation and limits

The publication bundle was checked in a clean directory containing the committed
repository plus the selected new artifacts, without access to local dataset
folders or build products.

Passed checks:

- Restore all three supplied LightGBM models, checking both compressed and raw SHA-256.
- Reaggregate the three search-reuse query cohorts: recorded mean/P99 latency,
  distance computations and evaluated recall match their summary JSON files.
- Reproduce the hard-query 1000-to-2000 search-reuse improvement: approximately
  31.505% less acquisition time and 59.671% fewer distance computations.
- Run the existing frontier/operating-point analysis self-test.
- Render introduction, observation, Pareto and offered-load/worker-scaling plots.
- Execute all plotting notebooks for dynamic, static, repair/cleanup and write-share results.
- Validate the offered-load matrix's factorial coverage, accounting and correctness counters.
- Test new data utilities on independent tiny examples: binary slicing, ordered
  NPY concatenation, exact IP/L2 top-k against NumPy, and overwrite refusal.
- Check 39 local vector/GT/index/feature files against the recorded sampled
  fingerprints. This checks local identity, not public download availability.

These checks establish that the supplied analysis/building blocks run. They do
not establish that a re-rendered plot matches every numerical detail in the
latest PDF, nor that historical configurations match the latest prose. The map
explicitly marks such correspondence as unverified where applicable.

Not performed: five-hour/12-hour dataset-scale reruns, recovery of absent
seed-level logs, validation of missing baseline integrations, or reconstruction
of the original partial indexes. Large corpus inputs still lack a complete,
verified public acquisition path. Eighteen paper items currently have no located
original run provenance; see the map rather than interpreting their manuscript
excerpts as measured evidence.
