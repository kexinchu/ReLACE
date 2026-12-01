#!/usr/bin/env python3
"""Finalize completed raw runs into validated tables, figures, and checksums."""

import argparse, hashlib, importlib.util, json, shutil, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent; OUT=ROOT/"Results/Revision-Experiments"

def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/f"{name}.py"); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def run(*args): subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)

def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda:fp.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--label",default="formal"); ap.add_argument("--minutes",type=int,default=30)
    ap.add_argument("--experiment",action="append",choices=["exp1","exp2","exp3"],required=True); a=ap.parse_args()
    run(HERE/"selftest_analysis.py")
    run(HERE/"preflight.py")
    environment_start=OUT/f"manifests/{a.label}-environment-start.json"
    environment=OUT/f"manifests/{a.label}-environment.json"
    run(HERE/"capture_environment.py","--output",environment)
    figures=OUT/f"figures/{a.label}"; artifacts=[]
    if "exp1" in a.experiment:
        raw=OUT/f"raw/exp1-{a.label}"; processed=OUT/f"processed/exp1-{a.label}.csv"
        load("run_exp1").aggregate(raw,processed)
        validation=OUT/f"validation/exp1-{a.label}.json"
        run(HERE/"validate_exp1.py","--raw",raw,"--minutes",a.minutes,
            "--require-instrumentation","--output",validation)
        run(HERE/"plot_results.py","--exp1",processed,"--out-dir",figures)
        table=OUT/f"tables/exp1-{a.label}"; run(HERE/"analyze_exp1.py","--input",processed,"--out-dir",table)
        artifacts += [processed,validation,*figures.glob("exp1_*"),*table.iterdir(),
                      *(p for p in raw.rglob("*") if p.is_file())]
    if "exp2" in a.experiment:
        raw=OUT/f"raw/exp2-{a.label}"; processed=OUT/f"processed/exp2-{a.label}.csv"
        load("run_exp2").aggregate(raw,processed)
        validation=OUT/f"validation/exp2-{a.label}.json"
        run(HERE/"validate_exp2.py","--input",processed,"--minutes",a.minutes,"--output",validation)
        run(HERE/"plot_results.py","--exp2",processed,"--out-dir",figures)
        table=OUT/f"tables/exp2-{a.label}"; run(HERE/"select_operating_points.py","--input",processed,"--out-dir",table)
        artifacts += [processed,validation,*figures.glob("exp2_*"),*table.iterdir(),
                      *(p for p in raw.rglob("*") if p.is_file())]
    if "exp3" in a.experiment:
        raw=OUT/f"raw/exp3-{a.label}"; processed=OUT/f"processed/exp3-{a.label}.csv"
        load("run_exp3").aggregate(raw,processed)
        run(HERE/"plot_results.py","--exp3",processed,"--out-dir",figures)
        table=OUT/f"tables/exp3-{a.label}"; run(HERE/"validate_exp3.py","--input",processed,"--minutes",a.minutes,"--out-dir",table)
        artifacts += [processed,*figures.glob("exp3_*"),*table.iterdir(),
                      *(p for p in raw.rglob("*") if p.is_file())]
    if set(a.experiment) == {"exp1","exp2","exp3"}:
        report=OUT/f"report/{a.label}-summary.md"
        run(HERE/"write_report.py",
            "--exp1",OUT/f"processed/exp1-{a.label}.csv",
            "--exp2-selected",OUT/f"tables/exp2-{a.label}/operating_points.csv",
            "--exp3",OUT/f"processed/exp3-{a.label}.csv",
            "--output",report)
        artifacts.append(report)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True).strip()
    binary_dir=OUT/"binaries"; binary_dir.mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/"relance/build/test/test_ours",binary_dir/f"test_ours-{a.label}-instrumented")
    shutil.copy2(ROOT/"NGFix/build/test/test_ngfix_online_rebuild_v2",binary_dir/f"test_ngfix-{a.label}")
    patch=OUT/f"manifests/{a.label}-tracked-source.patch"
    patch.parent.mkdir(parents=True,exist_ok=True)
    patch.write_bytes(subprocess.check_output(["git","diff","--binary","--no-ext-diff"],cwd=ROOT))
    # A git patch cannot carry untracked experiment drivers.  Preserve full
    # byte-for-byte source copies as well, so the result bundle remains usable
    # even when the scripts were not committed in the checkout being measured.
    source_relpaths = [
        path.relative_to(ROOT) for path in HERE.iterdir() if path.is_file()
    ] + [Path(path) for path in (
        "relance/ourslib/main.cc", "relance/ourslib/graph/hnsw_ours.h",
        "relance/ourslib/utils/fairness_stats.h",
        "NGFix/test/test_ngfix_online_rebuild_v2.cc", "NGFix/ngfixlib/graph/hnsw_ngfix.h",
        "NGFix/test/CMakeLists.txt",
    )]
    snapshot_dir = OUT/f"source/{a.label}"
    snapshot_files = []
    for relative in source_relpaths:
        destination = snapshot_dir/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, destination)
        snapshot_files.append(destination)
    artifacts += [environment, OUT/"preflight.json"]
    if environment_start.is_file(): artifacts.append(environment_start)
    artifacts += list((OUT/"binaries").glob("*")) if (OUT/"binaries").is_dir() else []
    artifacts += [patch]
    artifacts += snapshot_files
    artifacts += [p for p in HERE.iterdir() if p.is_file()]
    artifacts += [ROOT/p for p in source_relpaths if (ROOT/p).is_file()]
    manifest={"git_commit":commit,"git_status":git_status,"label":a.label,
              "measurement_minutes":a.minutes,"artifacts":{},"inputs":{}}
    for path in sorted(set(artifacts)):
        if path.is_file(): manifest["artifacts"][str(path.relative_to(ROOT))]={"bytes":path.stat().st_size,"sha256":sha256(path)}
    # Full hashes are intentionally deferred until every measured process has
    # exited: reading the ~100 GiB input set during a run would perturb latency.
    dataset_config = load("run_exp2").DATASETS
    input_paths = {
        ROOT/value for config in dataset_config.values()
        for key,value in config.items() if key != "metric"
    }
    for path in sorted(input_paths):
        print(f"hashing input: {path.relative_to(ROOT)}", flush=True)
        manifest["inputs"][str(path.relative_to(ROOT))] = {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    target=OUT/f"manifests/{a.label}.json"; target.parent.mkdir(parents=True,exist_ok=True); target.write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"wrote {target}")

if __name__=="__main__": main()
