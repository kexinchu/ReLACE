#!/usr/bin/env python3
"""Capture the host/software context needed to interpret performance runs."""

import argparse, json, os, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def command(*args):
    try: return subprocess.check_output(args,cwd=ROOT,text=True,stderr=subprocess.STDOUT).strip()
    except Exception as exc: return f"ERROR: {exc}"

def read(path):
    try: return Path(path).read_text().strip()
    except Exception as exc: return f"ERROR: {exc}"

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--output",required=True); a=ap.parse_args()
    packages={}
    for name in ("numpy","pandas","matplotlib","psutil","yaml"):
        try:
            module=__import__(name); packages[name]=getattr(module,"__version__","unknown")
        except Exception as exc: packages[name]=f"missing: {exc}"
    process_snapshot = command("ps","-eo","user,pid,psr,pcpu,pmem,cmd","--sort=-pcpu")
    process_snapshot = "\n".join(process_snapshot.splitlines()[:51])
    report={
      "captured_at_utc":datetime.now(timezone.utc).isoformat(), "hostname":platform.node(),
      "platform":platform.platform(), "python":sys.version, "packages":packages,
      "git_commit":command("git","rev-parse","HEAD"), "git_status":command("git","status","--short"),
      "compiler":command("c++","--version").splitlines()[0], "cmake":command("cmake","--version").splitlines()[0],
      "cpu":command("lscpu"), "memory":command("free","-h"), "kernel":command("uname","-a"),
      "numa":command("numactl","--hardware"),
      "cpu_governor":read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
      "transparent_hugepage":read("/sys/kernel/mm/transparent_hugepage/enabled"),
      "thread_environment":{key:os.environ.get(key) for key in (
          "OMP_NUM_THREADS","OMP_PROC_BIND","OMP_PLACES","MKL_NUM_THREADS")},
      "load":command("uptime"),
      "top_processes":process_snapshot,
    }
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2)+"\n")
    print(out)

if __name__=="__main__": main()
