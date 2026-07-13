# Baseline Integration Notes

This repository should not vendor full third-party baseline repositories.
Instead, keep only:

1. scripts needed to run our experiments;
2. small source files we added for the experiments;
3. patch files against the upstream baseline repositories;
4. documentation that records the expected external repository locations.

Expected local checkout layout used during the revision experiments:

| Baseline | External checkout | Files stored here |
| --- | --- | --- |
| NGFix | in-tree `NGFix/` | scripts and test harnesses in this repo |
| RoarGraph | `/path/to/RoarGraph` | `baselines/roargraph/` patches/files |
| DiskANN | `/path/to/DiskANN` | `baselines/diskann/` patches/files |

For artifact review, clone the upstream third-party repository separately, then
apply the patch and copy the added files listed in the corresponding baseline
subdirectory.

The local absolute paths above are provenance only. The reproduction READMEs use
portable `/path/to/...` placeholders and record the exact upstream commit tested
during cleanup:

| Baseline | Remote | Base commit |
| --- | --- | --- |
| RoarGraph | `https://github.com/matchyc/RoarGraph.git` | `7c9ef95dcb9b1022a2e3b8dfee55409ad73c605e` |
| DiskANN | `https://github.com/matchyc/DiskANN.git` | `77a36ae1eebe7fe60eca82466cb9d30e9a1b319b` |

## What Is Reproducible From This Directory

This directory is intended to let a reviewer reconstruct the baseline code used
by the paper without vendoring full third-party repositories:

1. clone the third-party repo;
2. checkout the recorded base commit;
3. apply the tracked patch;
4. copy the added harness files;
5. build the added targets;
6. run the documented commands with the artifact dataset/index paths.

It does not include large datasets, generated graph indexes, raw per-minute
logs, or the full third-party repositories.
