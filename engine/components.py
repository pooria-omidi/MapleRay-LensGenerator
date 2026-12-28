"""Install private, hash-locked runtimes. The ready path never contacts an index."""
from __future__ import annotations
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

ENGINE = Path(__file__).resolve().parent
HOME = ENGINE.parent
STATE = HOME/".runtime"
UV = STATE/"uv.exe"
UV_SHA = "6f6a56ca3972fb9cee588969bb47ae8578c8a19e484eb3cb6bea3aeaca8f4646"
DESKTOP = HOME/".venv/Scripts/python.exe"
MODEL = HOME/".venv-model/Scripts/python.exe"
NVRTC = STATE/"nvrtc/nvidia/cuda_nvrtc/bin"
OPTIONS = dict(cwd=HOME,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


def package_lock(name):
    if name not in ("desktop","gpu","export"):
        raise ValueError("Unknown component.")
    return HOME/"locks"/(name+".txt")


def ready(name):
    stamp = STATE/(name+".ready")
    if not stamp.is_file() or stamp.read_text().strip()!=sha256(package_lock(name).read_bytes()).hexdigest():
        return False
    if name=="gpu":
        return all((NVRTC/f).is_file() for f in ("nvrtc64_120_0.dll","nvrtc-builtins64_128.dll"))
    python = DESKTOP if name=="desktop" else MODEL
    site = python.parents[1]/"Lib/site-packages"
    packages = ("numpy","scipy","PySide6","shiboken6","openpyxl","ziglang") if name=="desktop" else ("torch","numpy")
    return python.is_file() and all((site/p/"__init__.py").is_file() for p in packages)


def run(*args):
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env.pop("UV_INDEX_URL", None)
    env.pop("UV_EXTRA_INDEX_URL", None)
    # The private installation is persistent. A second copy of every extracted
    # wheel in uv's cache would add several GB once export is enabled.
    env.update(TEMP=str(STATE), TMP=str(STATE), UV_NO_CACHE="1", UV_NO_CONFIG="1",
               UV_CACHE_DIR=str(STATE/"cache"),UV_PYTHON_INSTALL_DIR=str(STATE/"python"),
               UV_PYTHON_BIN_DIR=str(STATE/"bin"),UV_DEFAULT_INDEX="https://pypi.org/simple",
               UV_HTTP_TIMEOUT="180",UV_LINK_MODE="copy",UV_NO_PROGRESS="1")
    result = subprocess.run([str(x) for x in args], env=env, **OPTIONS, capture_output=True,
                            encoding="utf8", errors="replace")
    if result.returncode:
        tail="\n".join((result.stdout+result.stderr).splitlines()[-6:])
        raise RuntimeError(f"Setup failed. Check your network or available space, then retry.\n{tail}")


def ensure(name):
    if ready(name):
        return
    if not UV.exists() or sha256(UV.read_bytes()).hexdigest()!=UV_SHA:
        raise RuntimeError("Run Start Lens Generator.cmd to set up the verified local package manager.")
    if name=="export":
        run(UV,"venv","--managed-python","--no-project","--allow-existing","--python","cpython-3.12",".venv-model")
    program = MODEL if name=="export" else DESKTOP
    args=[UV,"pip","install","--only-binary",":all:","--require-hashes","--python",program,
          "-r",package_lock(name)]
    if name=="gpu":
        args.extend(["--target",STATE/"nvrtc"])
    run(*args)
    if name=="desktop":
        run(program,"-I","-B","-c","import numpy,openpyxl,ziglang,defusedxml; from scipy.optimize import least_squares; from PySide6 import QtWidgets,QtSvg")
    if name=="export":
        run(program,"-I","-B","-c","import torch,numpy; assert torch.version.cuda is None")
    (STATE/(name+".ready")).write_text(sha256(package_lock(name).read_bytes()).hexdigest()+"\n")
    if not ready(name):
        raise RuntimeError(f"The {name} environment is incomplete. Retry setup.")


if __name__ == "__main__":
    sys.path.insert(0,str(ENGINE))
    name = sys.argv[1] if len(sys.argv)>1 else "desktop"
    if not ready(name):
        print(f"Installing {name} dependencies. The first download may take several minutes.",flush=True)
    if name=="gpu":
        import gpu
        gpu.driver()
    ensure(name)
    if name=="desktop":
        import build_cpu
        if not build_cpu.ready():
            build_cpu.build()
