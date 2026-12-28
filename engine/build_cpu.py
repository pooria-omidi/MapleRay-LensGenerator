"""Build the MapleRay tracing and CPU optimization library from checked-in source."""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent / ".runtime"
DLL = RUNTIME / {"win32":"lenscore.dll", "darwin":"liblenscore.dylib"}.get(sys.platform, "liblenscore.so")
SOURCES = [HERE/name for name in ("cpu.cpp", "mapleray.cpp", "vision.cpp",
                                  "periscope.cpp", "anamorphic.cpp")]
STAMP = DLL.with_suffix(".sha256")


def fingerprint():
    h = hashlib.sha256((sys.platform+platform.machine()).encode())
    for f in [Path(__file__), HERE/"iris.cu", *SOURCES]:
        h.update(f.name.encode())
        h.update(f.read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def ready():
    if not (DLL.is_file() and STAMP.is_file()):
        return False
    return STAMP.read_text().strip() == fingerprint()+" "+hashlib.sha256(DLL.read_bytes()).hexdigest()


def build(compiler="zig"):
    RUNTIME.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUNTIME, ignore_cleanup_errors=True) as work:
        folder = Path(work)
        dest = folder / DLL.name
        names = [os.path.relpath(p, folder) for p in SOURCES]
        env = os.environ.copy()
        if compiler == "msvc":
            vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
            root = subprocess.check_output([str(vswhere), "-latest", "-products", "*", "-requires",
                                            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                            "-property", "installationPath"], text=True).strip()
            config = Path(root) / "VC/Auxiliary/Build/vcvars64.bat"
            if not config.is_file():
                raise RuntimeError("No x64 MSVC toolchain found.")
            cmd = folder / "compile.cmd"
            cmd.write_text(f'@call "{config}" >nul || exit /b 1\n'
                           'cl /nologo /MP4 /Gy /EHsc /std:c++20 /MT /LD /O2 /fp:precise /utf-8 '
                           +' '.join(names)+' /link /OPT:REF /OUT:'+DLL.name+'\n',encoding="mbcs")
            args = ["cmd.exe","/d","/c","compile.cmd"]
        else:
            if compiler == "zig":
                import ziglang
                zig = Path(ziglang.__file__).parent/("zig.exe" if os.name=="nt" else "zig")
                args = [str(zig), "c++"]
                env.update(ZIG_GLOBAL_CACHE_DIR=str(RUNTIME/"zig-cache"),
                           ZIG_LOCAL_CACHE_DIR=str(RUNTIME/"zig-local"))
            else:
                args = [os.environ.get("CXX", "c++")]
            args += ["-std=c++20","-O2","-ffp-contract=off","-shared",*names,"-o",DLL.name]
            if sys.platform != "win32":
                args += ["-fPIC","-pthread"]
        print("Building lens search and MapleRay tracing from source…", flush=True)
        job = subprocess.run(args, cwd=folder, env=env)
        if job.returncode:
            raise RuntimeError(f"{compiler} build failed ({job.returncode}, 0x{job.returncode&0xffffffff:08x}).")
        if not dest.is_file():
            raise RuntimeError("The native build produced no library.")
        os.replace(dest, DLL)
        STAMP.write_text(fingerprint()+" "+hashlib.sha256(DLL.read_bytes()).hexdigest()+"\n")
        print("Built", DLL.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--compiler",choices=("zig","msvc","system"),default="zig")
    p.add_argument("--force", action="store_true")
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    if opts.check:
        sys.exit(0 if ready() else 1)
    if opts.force or not ready():
        build(opts.compiler)
