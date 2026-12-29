#!/usr/bin/env bash
# Run the original desktop GUI on a private virtual display and save a screenshot.
# usage: gui.sh [output.png] [seconds to wait before the screenshot]
# There is no TCP listener: Xvfb is started with -nolisten tcp and nothing is tunneled.
set -euo pipefail
out=$(realpath -m "${1:-exports/gui.png}"); wait_s=${2:-10}
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
mkdir -p "$(dirname "$out")" .runtime
Xvfb -displayfd 5 -screen 0 1600x1000x24 -nolisten tcp 5>.runtime/display 2>.runtime/xvfb.log & x=$!
g=
trap 'kill $g $x 2>/dev/null || true' EXIT
for _ in $(seq 50); do [ -s .runtime/display ] && break; sleep .1; done
export DISPLAY=:$(cat .runtime/display) QT_QPA_PLATFORM=xcb
.venv/bin/python -B -X utf8 app/start.pyw >.runtime/gui.log 2>&1 & g=$!
sleep "$wait_s"
kill -0 "$g" 2>/dev/null || { echo "The GUI stopped:"; cat .runtime/gui.log; exit 1; }
.venv/bin/python -B - "$out" <<'PY'
import sys
from PySide6.QtGui import QGuiApplication
app = QGuiApplication([])
shot = app.primaryScreen().grabWindow(0)
assert not shot.isNull() and shot.save(sys.argv[1]), "Screenshot failed"
print("Saved", sys.argv[1])
PY
