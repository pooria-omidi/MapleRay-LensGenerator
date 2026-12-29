#!/usr/bin/env bash
# Prepare MapleRay Lens Generator on Linux x86-64 (Claude Code cloud sessions).
# Safe to repeat: a prepared checkout only reruns the smoke test.
# Everything lands in git-ignored .venv/ and .runtime/. No tracked file changes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
skill=.claude/skills/mapleray/scripts
py=.venv/bin/python
lock=locks/linux.txt
stamp=.runtime/linux-desktop.ready

[ "$(uname -sm)" = "Linux x86_64" ] || { echo "This script supports Linux x86-64. On Windows use 'Start Lens Generator.cmd'." >&2; exit 1; }
mkdir -p .runtime

# 1. System libraries that the PySide6 wheel does not bundle, plus a virtual display.
missing=()
while read -r file package; do
  ldconfig -p | grep -q "$file" || missing+=("$package")
done <<'LIBS'
libEGL.so.1 libegl1
libGL.so.1 libgl1
libfontconfig.so.1 libfontconfig1
libdbus-1.so.3 libdbus-1-3
libxkbcommon.so.0 libxkbcommon0
libxkbcommon-x11.so.0 libxkbcommon-x11-0
libxcb-cursor.so.0 libxcb-cursor0
libxcb-icccm.so.4 libxcb-icccm4
libxcb-keysyms.so.1 libxcb-keysyms1
libxcb-shape.so.0 libxcb-shape0
LIBS
command -v Xvfb >/dev/null || missing+=(xvfb)
if [ ${#missing[@]} -gt 0 ]; then
  echo "Installing system packages: ${missing[*]}"
  if [ "$(id -u)" = 0 ]; then root=(); else root=(sudo -n); fi
  "${root[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y -q "${missing[@]}" >.runtime/apt.log 2>&1 || {
    "${root[@]}" apt-get update -q >>.runtime/apt.log 2>&1 || true
    "${root[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y -q "${missing[@]}" >>.runtime/apt.log 2>&1
  } || { tail -5 .runtime/apt.log >&2; exit 1; }
fi

# 2. Python 3.12 with the project's own hash-locked packages.
want=$(sha256sum "$lock" | cut -d' ' -f1)
if [ "$(cat "$stamp" 2>/dev/null)" != "$want" ] || ! $py -c "import numpy, scipy, openpyxl, defusedxml, ziglang, PySide6" 2>/dev/null; then
  echo "Installing locked Python packages"
  rm -f "$stamp"
  if command -v uv >/dev/null; then
    uv venv -q --allow-existing --python 3.12 .venv
    uv pip install -q --python $py --only-binary :all: --require-hashes -r "$lock"
  else
    python3.12 -m venv .venv
    $py -m pip install -q --only-binary :all: --require-hashes -r "$lock"
  fi
  echo "$want" >"$stamp"
fi

# 3. Native kernels, built from the checked-in source with the repository's build script.
$py -B engine/build_cpu.py --compiler zig
# Zig targets the build machine's CPU. A cached library can fail on another CPU model,
# so load and trace with it here, and rebuild once if that fails.
smoke() { $py -B -X utf8 -m unittest discover -s checks -p test_engine.py >.runtime/smoke.log 2>&1; }
if ! smoke; then
  echo "Kernel smoke test failed. Rebuilding for this CPU."
  $py -B engine/build_cpu.py --compiler zig --force
  smoke || { tail -20 .runtime/smoke.log >&2; exit 1; }
fi

if [ "${1:-}" = "--verify" ]; then
  bash $skill/verify.sh
fi
echo "MapleRay $(cat VERSION) ready: $py"
