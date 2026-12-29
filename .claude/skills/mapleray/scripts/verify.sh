#!/usr/bin/env bash
# Run the repository's CPU checks in parallel, then an independent re-trace.
# test_preview, test_sweep and test_systems are scripts. unittest discovery finds
# zero tests in them, so they must be run directly.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
export QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=(.venv/bin/python -B -X utf8)
logs=.runtime/verify; mkdir -p "$logs"
declare -A jobs
start() { local name=$1; shift; timeout 600 "$@" >"$logs/$name.log" 2>&1 & jobs[$name]=$!; }

start unit     "${py[@]}" -m unittest discover -s checks -v
start preview  "${py[@]}" checks/test_preview.py
start sweep    "${py[@]}" checks/test_sweep.py
start systems  "${py[@]}" checks/test_systems.py
start desktop  "${py[@]}" checks/verify.py --quick
start design   "${py[@]}" .claude/skills/mapleray/scripts/design.py run infinity --count 2 --seed 24681 --out .runtime/verify/design --replace

bad=0
for name in unit preview sweep systems desktop design; do
  if wait "${jobs[$name]}"; then echo "PASS  $name"; else echo "FAIL  $name (exit $?)"; tail -15 "$logs/$name.log"; bad=1; fi
done
grep -E "^Ran " "$logs/unit.log"
grep -E "independent" "$logs/design.log"
exit $bad
