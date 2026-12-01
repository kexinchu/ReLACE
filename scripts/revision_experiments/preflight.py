#!/usr/bin/env python3
"""Fast, non-destructive validation of revision experiment inputs."""

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

from run_exp2 import DATASETS, ROOT


def header(path):
    with path.open("rb") as fp:
        raw = fp.read(8)
    if len(raw) != 8:
        raise ValueError(f"short binary header: {path}")
    return struct.unpack("<II", raw)


def sampled_fingerprint(path, sample_bytes=1024*1024):
    """Fast identity check: hash file size plus first/last 1 MiB."""
    size=path.stat().st_size; digest=hashlib.sha256(); digest.update(str(size).encode())
    with path.open("rb") as fp:
        digest.update(fp.read(sample_bytes))
        if size > sample_bytes:
            fp.seek(max(0,size-sample_bytes)); digest.update(fp.read(sample_bytes))
    return {"path":str(path.relative_to(ROOT)),"bytes":size,
            "sampled_sha256":digest.hexdigest(),"sample_bytes_per_edge":sample_bytes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "Results/Revision-Experiments/preflight.json"))
    args = ap.parse_args()
    report = {"datasets": {}, "binaries": {}}
    for binary in [ROOT/"relance/build/test/test_ours", ROOT/"NGFix/build/test/test_ngfix_online_rebuild_v2"]:
        report["binaries"][str(binary.relative_to(ROOT))] = {
            "exists": binary.is_file(), "executable": os.access(binary, os.X_OK),
            "size_bytes": binary.stat().st_size if binary.exists() else 0,
            "sampled_fingerprint": sampled_fingerprint(binary) if binary.exists() else None,
        }
    for name, cfg in DATASETS.items():
        paths = {key: ROOT/value for key, value in cfg.items() if key != "metric"}
        qn, qd = header(paths["query"]); gn, gd = header(paths["gt"]); an, ad = header(paths["add"])
        checks = {
            "query_gt_rows_compatible": gn <= qn,
            "query_add_dimensions_match": qd == ad,
            "gt_has_recall_at_10": gd >= 10,
            "all_files_nonempty": all(p.is_file() and p.stat().st_size > 8 for p in paths.values()),
            "methods_share_initial_graph": (
                paths["base_relace"].resolve() == paths["base_ngfix"].resolve()
                and sampled_fingerprint(paths["base_relace"])["sampled_sha256"]
                    == sampled_fingerprint(paths["base_ngfix"])["sampled_sha256"]),
        }
        report["datasets"][name] = {
            "query": {"rows": qn, "dim": qd}, "gt": {"rows": gn, "dim": gd},
            "additional": {"rows": an, "dim": ad},
            "inputs": {key:sampled_fingerprint(path) for key,path in paths.items()},
            "checks": checks,
        }
    report["ok"] = all(x["exists"] and x["executable"] for x in report["binaries"].values()) and all(
        all(ds["checks"].values()) for ds in report["datasets"].values())
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__": main()
