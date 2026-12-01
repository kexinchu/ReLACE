#!/usr/bin/env bash
# Build the supported native entry points without datasets or trained models.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
jobs="${JOBS:-4}"

cmake -S "$repo_root/relance" -B "$repo_root/relance/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$repo_root/relance/build" --parallel "$jobs" --target test_ours test_repair_candidates
cmake -S "$repo_root/NGFix" -B "$repo_root/NGFix/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$repo_root/NGFix/build" --parallel "$jobs" --target test_ngfix_online_rebuild_v2 bench_search_reuse test_search_reuse

"$repo_root/relance/build/test/test_repair_candidates"
"$repo_root/NGFix/build/test/test_search_reuse"
"$repo_root/relance/build/test/test_ours" --help
