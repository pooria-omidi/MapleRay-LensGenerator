---
name: mapleray
description: Design, simulate, optimize, screen and verify lenses with this repository's MapleRay Lens Generator engines on Linux or in a Claude Code cloud session. Use for any optical task here (spherical lens at infinity or finite distance, macro, object or double telecentric, periscope telephoto, anamorphic projection), for spot, RMS or distortion results, for glass catalogs, for running or screenshotting the GUI, and for installing or checking the engines.
---

# MapleRay Lens Generator

Run commands from the repository root. Scripts are in `.claude/skills/mapleray/scripts/`.

## 1. Prepare

```bash
bash .claude/skills/mapleray/scripts/setup.sh
```

Always run this first. It takes seconds when the engine is ready and installs or rebuilds what is missing.
Add `--verify` after an engine or dependency change, or when the user asks for verification. If it fails,
report the failure. Never replace engine output with estimated numbers.

## 2. Get the specification

Ask for the main inputs the user has not given: system, focal length or magnification, f-number or NA,
field or object and sensor size, wavelengths, size limits, image quality limits and glass catalog.
Defaults are examples, not requirements. Use one only if the user agrees or asks for a demonstration,
and list it as an assumption. `design.py` prints the defaults it used.

```bash
.venv/bin/python -B .claude/skills/mapleray/scripts/design.py list
```

Say so when a request is outside the engines: aspheres, freeforms, tilt, decenter, zoom, wavelengths other
than F, d and C, tolerancing, coatings, thermal effects, diffraction, MTF, stray light.

## 3. Run

```bash
.venv/bin/python -B .claude/skills/mapleray/scripts/design.py run infinity \
  --set efl=35 --set fno=4 --set halfField=12 --set elements=6 \
  --limit rms=5 --limit distortion=1 --count 3 --seed 24681
```

- Systems: `infinity`, `finite`, `macro`, `object_telecentric`, `double_telecentric`, `periscope`, `anamorphic`.
- `--limit` screens designs. The five application systems enable starter limits. `list` marks them.
- `--catalog FILE` reads AGF, XLSX or CSV glass. The default StudioGlass is synthetic and cannot be bought.
- More search effort: raise `--attempts` or change `--seed`.
- Exit status 0 means all requested designs were accepted, 2 a shortfall, 1 an error or a failed check.
  For a shortfall, report the rejection counts. Do not loosen a limit without asking.

Output goes to `exports/<system>_<time>/`: `report.md`, `run.json`, and for each design a JSON with full precision,
a CSV prescription, a layout SVG and a spot SVG. Look at the images before describing them.

## 4. Verify and report

- Spherical systems: `independent.py` re-traces the export with separate NumPy code and must print `agrees: true`.
  `design.py` does this for every design. To repeat it: `.venv/bin/python -B .claude/skills/mapleray/scripts/independent.py exports/RUN/design_01.json`
- Other systems: the engine compares its compiled trace with its own Python replay. That is a cross-check
  within the project, not a third-party result.
- Quote numbers from the files with units and seed. State assumptions, synthetic glass and that results are
  nominal geometric ray traces. The search is heuristic: "no design found" does not prove that none exists.
- Seeds repeat on the same machine and build. Search results can differ on another platform.

## GUI

The GUI is a PySide6 desktop program. There is no web interface or server, and a cloud session has no
documented way to open a port to the user's browser.

```bash
bash .claude/skills/mapleray/scripts/gui.sh exports/gui.png 10
```

This runs the original program on a private virtual display and saves a screenshot. For interactive use the user
runs `Start Lens Generator.cmd` on Windows. Do not expose the display with VNC, a tunnel or a public URL.

## Boundaries

- Do not edit `engine/`, `app/` or `training/` for a design task. The algorithms stay as published.
- This repository may be public. Keep prescriptions, vendor catalogs, customer specifications and reports in
  the git-ignored `exports/` and `catalogs/`. Never use `git add -f` on them. Check `git status` before a commit.
- The container is temporary. Send the user the result files they want to keep.

Installation details and known limits: [docs/cloud.md](../../../docs/cloud.md).
