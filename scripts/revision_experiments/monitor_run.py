#!/usr/bin/env python3
"""Run one experiment command and sample whole-process-tree resource usage."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def executable_metadata(command):
    """Record both a launcher (if any) and the actual benchmark executable."""
    candidates = []
    launcher = shutil.which(command[0])
    if launcher:
        candidates.append(Path(launcher).resolve())
    if Path(command[0]).name == "taskset":
        index = 1
        while index < len(command):
            if command[index] in {"-c", "--cpu-list"}:
                index += 2
                continue
            if command[index].startswith("-"):
                index += 1
                continue
            target = Path(command[index])
            resolved = target.resolve() if target.is_file() else shutil.which(command[index])
            if resolved:
                candidates.append(Path(resolved))
            break
    result = []
    for path in dict.fromkeys(candidates):
        result.append({"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)})
    return result


def tree(root):
    try:
        return [root, *root.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return []


def host_process_snapshot(limit=20):
    """Capture potential co-tenant interference without sampling delays."""
    rows = []
    now = time.time()
    for proc in psutil.process_iter(["pid", "name", "username", "cmdline", "memory_info", "cpu_times"]):
        try:
            info = proc.info
            times = info["cpu_times"]
            memory = info["memory_info"]
            age_seconds = max(now - proc.create_time(), 1e-9)
            rows.append({
                "pid": info["pid"],
                "name": info["name"],
                "username": info["username"],
                "cpu_seconds": times.user + times.system,
                "lifetime_cpu_cores": (times.user + times.system) / age_seconds,
                "rss_bytes": memory.rss,
                "cpu_affinity": proc.cpu_affinity(),
                "command": info["cmdline"],
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError):
            continue
    rows.sort(key=lambda row: (row["lifetime_cpu_cores"], row["rss_bytes"]), reverse=True)
    return rows[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="per-sample CSV")
    ap.add_argument("--summary", required=True, help="one-row JSON summary")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        ap.error("missing command after --")

    samples_path, summary_path = Path(args.samples), Path(args.summary)
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    started_loadavg = os.getloadavg()
    host_processes_start = host_process_snapshot()
    executables = executable_metadata(command)
    proc = subprocess.Popen(command, start_new_session=True)
    root = psutil.Process(proc.pid)
    previous_cpu = 0.0
    previous_t = started
    rows = []
    peak_rss = 0
    # Persist samples as they are collected. A killed multi-hour run then still
    # leaves a useful resource trace instead of losing every in-memory sample.
    with samples_path.open("w", newline="") as samples_fp:
        writer = csv.writer(samples_fp)
        writer.writerow(["elapsed_s", "cpu_cores", "rss_bytes"])
        samples_fp.flush()
        while proc.poll() is None:
            now = time.monotonic()
            cpu = rss = 0.0
            for child in tree(root):
                try:
                    ct = child.cpu_times()
                    cpu += ct.user + ct.system
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            dt = max(now - previous_t, 1e-9)
            cores = max(cpu - previous_cpu, 0.0) / dt
            peak_rss = max(peak_rss, int(rss))
            row = (now - started, cores, int(rss))
            rows.append(row)
            writer.writerow(row)
            samples_fp.flush()
            previous_cpu, previous_t = cpu, now
            time.sleep(args.interval)
    returncode = proc.wait()
    ended = time.monotonic()

    # First sample includes startup CPU accumulated before the first poll; omit
    # it from the time-series mean when later samples are available.
    stable = rows[1:] or rows
    summary = {
        "command": command,
        "returncode": returncode,
        "wall_seconds": ended - started,
        "mean_cpu_cores": sum(r[1] for r in stable) / len(stable) if stable else 0.0,
        "mean_rss_bytes": sum(r[2] for r in stable) / len(stable) if stable else 0.0,
        "peak_rss_bytes": peak_rss,
        "sample_count": len(rows),
        "hostname": os.uname().nodename,
        "loadavg_start": started_loadavg,
        "loadavg_end": os.getloadavg(),
        "host_processes_start": host_processes_start,
        "host_processes_end": host_process_snapshot(),
        "executables": executables,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return returncode


if __name__ == "__main__":
    sys.exit(main())
