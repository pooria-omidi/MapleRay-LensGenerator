# Linux and Claude Code cloud sessions

[README](../README.md) · [Dependencies](../DEPENDENCIES.md) · [Verification](verification.md)

The published launcher targets Windows. This page covers a CPU setup for Linux x86-64, including Claude Code
on the web. It uses the original engines and GUI without source changes. The upstream project has
acceptance-tested Windows only.

## Set up and check

```bash
bash .claude/skills/mapleray/scripts/setup.sh --verify
```

The script can be repeated. It writes only to the git-ignored `.venv/` and `.runtime/`, apart from system packages.

1. Installs missing system libraries with `apt-get` (root or passwordless `sudo`).
2. Creates a Python 3.12 environment from [locks/linux.txt](../locks/linux.txt) with hash checking.
3. Builds `.runtime/liblenscore.so` with `engine/build_cpu.py` and the pinned Zig compiler.
4. Runs the kernel tests. Zig optimizes for the build machine, so the script rebuilds once if a cached library fails.
5. With `--verify`, runs all repository CPU checks in parallel and an independent re-trace. Logs are in `.runtime/verify/`.

In a clean cloud container with four cores, setup took about 18 s and verification about 29 s.

## Dependencies

| Component | Version | Purpose |
| --- | --- | --- |
| CPython | 3.12 | Runtime, from the system or [uv](https://docs.astral.sh/uv/) |
| NumPy, SciPy | 2.2.6, 1.15.2 | Numerical work and optimization |
| PySide6-Essentials, shiboken6 | 6.8.3 | GUI, and the run classes that the command line reuses |
| openpyxl, et-xmlfile, defusedxml | 3.1.5, 2.0.0, 0.7.1 | Glass catalog import |
| ziglang | 0.14.1 | C++20 compiler for the kernels |
| `libegl1 libgl1 libfontconfig1 libdbus-1-3 libxkbcommon0` | Distribution | Needed to import Qt |
| `libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 xvfb` | Distribution | GUI on a virtual display |

Python versions match [requirements.txt](../requirements.txt). `locks/desktop.txt` cannot be used on Linux because its
SciPy hash is for the Windows wheel. Network access is needed for PyPI and the Ubuntu package mirrors only.
The default "Limited" cloud network level with package managers allowed covers both.

## Use

```bash
.venv/bin/python -B .claude/skills/mapleray/scripts/design.py list
.venv/bin/python -B .claude/skills/mapleray/scripts/design.py run infinity --set efl=50 --set fno=5.6 --count 2
bash .claude/skills/mapleray/scripts/gui.sh exports/gui.png
```

The [skill](../.claude/skills/mapleray/SKILL.md) tells Claude how to use these. It loads when a session's checkout contains it.

## Automatic setup in new cloud sessions

Put this in the cloud environment's **Setup script** (environment menu, Edit). It runs in the folder that contains the checkout.

```bash
if [ -d MapleRay-LensGenerator ]; then
  setup=MapleRay-LensGenerator/.claude/skills/mapleray/scripts/setup.sh
  if [ -f "$setup" ]; then
    bash "$setup" --verify
  else
    echo "This branch has no MapleRay setup files"; false
  fi > mapleray_setup.log 2>&1 || echo "MapleRay setup failed, see mapleray_setup.log"
fi
```

A failure is logged and does not block the session. The script has to be on the branch that the session starts from.
Claude Code can cache the prepared container, so the skill also runs `setup.sh` at the start of each task.

## GUI access

Lens Generator is a Qt desktop program. It contains no web server and opens no TCP port. Claude Code's
[cloud documentation](https://code.claude.com/docs/en/cloud-environments) describes no way to reach a port in the container from a browser.
`gui.sh` therefore runs the program on a private virtual display and saves a screenshot.
A VNC server or tunnel would publish a program that has no login, so this setup does not include one.
For interactive work use `Start Lens Generator.cmd` on Windows.

## Limits on Linux

- CPU only. The CUDA path loads Windows libraries.
- The **training export** and the full `checks/verify.py` run need the Windows package manager in `engine/components.py`. `--quick` works.
- `app/start.pyw` reports a startup error through a Windows dialog. On Linux, read `.runtime/gui.log`.
- `unittest discover` finds no tests in `test_preview.py`, `test_sweep.py` and `test_systems.py`. They are scripts, and `verify.sh` runs them directly.

## Private data

Designs go to `exports/` and imported glass to `catalogs/`. Git ignores both, and `design.py` refuses an output folder
inside the checkout that Git does not ignore. Ignore rules do not stop `git add -f`, so check `git status` before each commit.
