# Installation and dependencies

The desktop launcher targets **64-bit Windows on x86-64** with Windows PowerShell 5.1. Run from a writable folder. No system-wide package installation, registry edit or administrator access is part of the setup. Only the Windows path has been acceptance-tested.

For a CPU setup on Linux or in a Claude Code cloud session, see [docs/cloud.md](docs/cloud.md).

## What gets installed

| When | Download estimate | Local files | Purpose |
| --- | ---: | --- | --- |
| First desktop launch | ~240 MiB | `.runtime/`, `.venv/` | Python, GUI, numerical work, material import and C++ build |
| First NVIDIA search | ~70 MiB | `.runtime/nvrtc/` | Compile the local CUDA kernels for the installed GPU |
| First training export | ~255 MiB | `.venv-model/` | Original CPU tensor writer and dataset reader |

Allow about 1.5 GiB for the prepared desktop and 3 GiB with both optional environments. Installation temporarily needs more room for downloads and wheel extraction. The sizes are estimates for the tested Windows versions. Exports and imported glass libraries take additional space.

**Start Lens Generator.cmd** calls [bootstrap.ps1](engine/bootstrap.ps1) with a process-scoped execution policy, verifies both the downloaded uv wheel and extracted executable against pinned SHA-256 values, and requests a managed CPython 3.12. The tested interpreter was 3.12.16. The uv release determines available Python builds. See [uv's Python distribution documentation](https://docs.astral.sh/uv/concepts/python-versions/).

Downloads come from the Python Package Index, its file host and GitHub release assets for Astral's Python builds. The app sends no prescriptions or catalogs to a service. Package setup uses binary wheels and requires hashes in [desktop.txt](locks/desktop.txt), [gpu.txt](locks/gpu.txt) and [export.txt](locks/export.txt). A successful setup writes local readiness stamps. A later start reuses prepared components. A lock or native source change can trigger another install or rebuild.

## Required packages

The readable list is [requirements.txt](requirements.txt). The launcher handles the compiler and native build too.

| Component | Version | Role and upstream terms |
| --- | --- | --- |
| [uv](https://github.com/astral-sh/uv/blob/main/LICENSE-MIT) | 0.14.0 | Managed Python and environments. MIT or Apache-2.0 |
| [CPython](https://docs.python.org/3.12/license.html) | 3.12 x64 | PSF terms and bundled third-party notices |
| [NumPy](https://numpy.org/doc/2.2/license.html) | 2.2.6 | Numerical arrays, BSD-3-Clause. Check the wheel's additional BLAS, LAPACK and runtime notices |
| [SciPy](https://github.com/scipy/scipy/blob/v1.15.2/LICENSE.txt) | 1.15.2 | CPU optimization for the application-specific lenses, BSD-3-Clause. The Windows wheel includes third-party notices in `scipy-1.15.2.dist-info/LICENSE.txt` |
| [PySide6-Essentials](https://pypi.org/project/PySide6-Essentials/6.8.3/) and [shiboken6](https://pypi.org/project/shiboken6/6.8.3/) | 6.8.3 | QtCore, QtGui, QtWidgets and QtSvg. Wheel metadata offers LGPL-3.0-only, GPL-2.0-only or GPL-3.0-only. See [Qt licensing](NOTICE.md#qt-for-python) |
| [openpyxl](https://pypi.org/project/openpyxl/3.1.5/) and [et-xmlfile](https://pypi.org/project/et-xmlfile/2.0.0/) | 3.1.5 and 2.0.0 | Excel input, MIT |
| [defusedxml](https://pypi.org/project/defusedxml/0.7.1/) | 0.7.1 | Safer XML parsing, PSFL |
| [ziglang](https://pypi.org/project/ziglang/0.14.1/) | 0.14.1 | Build-time C++20 toolchain, MIT for Zig. Compiler and linked runtimes may have further notices |

The search kernels, MapleRay tracing subset and training adapter are present as source. The project builds `.runtime/lenscore.dll` locally. No separate MapleRay installation, training repository, model weights, OpticStudio or CUDA toolkit is needed to run the CPU application.

## Optional components

**GPU** uses the NVIDIA driver already installed on Windows plus [NVRTC 12.8.93](https://pypi.org/project/nvidia-cuda-nvrtc-cu12/12.8.93/). It calls the CUDA Driver API on device 0. Use a supported NVIDIA architecture and a driver compatible with CUDA 12.8. Tested on a GeForce RTX 4090 Laptop GPU. Driver installation stays under the user's control. NVRTC is proprietary and subject to the [NVIDIA CUDA agreement](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html). See [requirements-gpu.txt](engine/requirements-gpu.txt).

**Export** uses the CPU-only Windows build of [PyTorch 2.8.0](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE) with NumPy 2.2.6 in its own process. PyTorch is BSD-3-Clause with bundled third-party licenses. The launcher checks that this wheel has no CUDA runtime dependency. These are the remaining packages pinned by [requirements-model.txt](engine/requirements-model.txt).

| Packages | Declared license family |
| --- | --- |
| filelock 4.6.1, setuptools 84.2.1 | MIT |
| fsspec 2026.9.0, Jinja2 3.1.6, MarkupSafe 3.0.4, networkx 3.7 | BSD-3-Clause |
| mpmath 1.3.0, sympy 1.14.0 | BSD |
| typing_extensions 4.16.0 | PSF-2.0 |

For exact notices inspect the installed `*.dist-info` folders in `.venv/Lib/site-packages`, `.venv-model/Lib/site-packages` and `.runtime/nvrtc`. Package metadata alone is insufficient for distributing a binary. Read the [release notes on licensing](NOTICE.md) before building an installer.

## Prepare for offline use

From PowerShell in the project root run the setup command, then run only the optional component commands you need. The GPU preparation step checks the NVIDIA driver.

```powershell
& '.\Start Lens Generator.cmd' --prepare
.\.venv\Scripts\python.exe -B -X utf8 .\engine\components.py export
.\.venv\Scripts\python.exe -B -X utf8 .\engine\components.py gpu
```

With the components available, verify the setup with the [checkout tests](README.md#check-a-checkout). Set `$env:UV_OFFLINE = "1"` in a fresh PowerShell session if you want uv to fail on any missing package download during that check.

## Recovery

- **Download or build interrupted** — Keep the checkout in place, check network access and free space, then restart the launcher. The console reports the failing step. In managed environments follow the organization's PowerShell policy.
- **Setup cannot verify uv** — Stop and obtain a trusted checkout. Do not bypass the digest check.
- **Moved checkout or broken environments** — Close all Lens Generator windows. Rename `.venv`, `.venv-model` and `.runtime` if present, then run the launcher to rebuild them. Keep `catalogs` and `exports`. Python environments contain absolute paths and should stay local to a checkout.
- **Locked DLL** — Close other windows using the same checkout. Use `.\.venv\Scripts\python.exe -B .\engine\build_cpu.py --force` to rebuild. An existing Visual Studio C++ x64 toolchain is an alternative via `--compiler msvc --force`. Check [Microsoft's redistribution terms](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution) before shipping MSVC outputs.
- **No supported GPU** — Choose CPU. A GPU error leaves the CPU path available.
- **Missing output** — Check the destination is writable and outside the protected reference dataset. The exporter publishes a new folder only after successful read-back.
