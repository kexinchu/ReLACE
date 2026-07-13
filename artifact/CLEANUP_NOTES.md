# Cleanup Notes

Cleanup timestamp directory:

```text
__old/20260713_030731/
```

Files were moved there rather than deleted. The manifest is:

```text
artifact/manifests/moved_to_old_files.txt
```

## What Was Moved

- local build trees (`**/build/`);
- Python cache directories (`**/__pycache__/`);
- local logs (`*.out`, `nohup*`) and launch PID files;
- raw revision experiment result directories after final summaries were copied
  into `artifact/results/`;
- older untracked figure/result directories under `Results/`;
- profiling helper vendored under NGFix (`FlameGraph`) that should not be part
  of the minimal artifact.

## What Was Not Moved

Large runtime dependencies remain in place because the existing scripts use
their paths directly:

- `data/` (~680 GB);
- `Models/model_path/` (~4 GB);
- external RoarGraph checkout: `/path/to/RoarGraph`;
- external DiskANN checkout: `/path/to/DiskANN`.

These are ignored by Git and documented as external artifacts/dependencies.

