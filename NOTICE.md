# Source and licensing

Copyright (c) 2026 Xiangjiang Bao

The [MIT License](LICENSE) covers this project's source code, documentation, synthetic example and screenshots. Preserve the copyright and permission notices in copies and substantial portions of the software. The dependencies installed by the launcher and any catalogs imported by a user have separate terms.

## Source in this repository

| Location | Origin and scope |
| --- | --- |
| `app/`, launch scripts and `checks/` | Lens Generator desktop interface, material import, optical measurements, setup and tests |
| [engine/mapleray.cpp](engine/mapleray.cpp) | Specialized spherical tracer adapted with the author's permission from MapleRay native revision `c508c92c4b3cc3f2e3b84f8acb0bc56d99b9f3c5`. It retains sequential intersections, Snell refraction, circular apertures and physical stop aiming. The desktop extension also accepts finite object coordinates. |
| `engine/vision*`, `engine/periscope*`, `engine/anamorphic*`, `engine/design_api.py` and `engine/systems.py` | This project's finite, folded and cylindrical design routines, acceptance checks and render data. The launcher installs the separate SciPy dependency from a pinned wheel. See [dependencies](DEPENDENCIES.md) for its terms and bundled notices. |
| `engine/iris.cu`, `engine/cuda_search.cu`, `engine/cpu.cpp` and Python search adapters | The author's optical structure generator, adapted from its Iris and POWER work on population proposals, optical scoring and damped least squares |
| [engine/anneal.py](engine/anneal.py) | A new controller shared by the CPU and CUDA backends. See [search methods](docs/search.md) for the decision rule and research references. |
| `training/` and `engine/train_export.py` | OpticalSmall-v3 feature generation, configuration, cache verification and the training data writer from the author's optical structure generator |
| `examples/StudioGlass.csv` and `docs/*.png` | Eight synthetic glasses and screenshots taken with those glasses |

## Research credit

Gao et al.'s [QGSO paper](https://doi.org/10.1109/TCI.2025.3545357) motivated the combination of population search and local optical refinement. See the authors' [research repository](https://github.com/LiGpy/QGSO) and our [bibliography](REFERENCES.bib). The desktop app uses its own annealing implementation. It does not bundle or import QGSO, OptiFusion or their data. This project's MIT license grants no rights in those external works.

The compatibility code in `training/` retains the literal `QGSO.final` in a legacy source label. That string is part of the versioned feature recipe. It does not load an external module. Some historical classification labels also retain their original spelling for training compatibility.

## Data and artwork

The source tree excludes vendor catalogs, training records, model weights, saved user libraries, build products and the MapleRay logo. No trademark license is granted. An export can contain material names, indices and dispersion coefficients even when it omits the original workbook. Check your supplier's terms before sharing those data.

## Qt for Python

Lens Generator loads PySide6 and Qt shared libraries dynamically from the local Python environment. Check [Qt 6.8 licensing by module](https://doc.qt.io/qt-6.8/licensing.html) and the [Qt for Python third-party notices](https://doc.qt.io/qtforpython-6.8/licenses.html) for the components and plugins in a distribution.

If distributing a combined work under the LGPL option, preserve notices, identify the libraries used, supply the LGPLv3 and GPLv3 texts and meet the applicable source and installation information requirements. Allow recipients to replace or relink compatible modified libraries and debug their changes. Review the rules on reverse engineering for that purpose in [LGPLv3 section 4](https://spdx.org/licenses/LGPL-3.0-only.html) and [Qt's LGPL guidance](https://www.qt.io/development/open-source-lgpl-obligations). Commercial Qt licenses have separate terms.

## Binary distribution

This checkout supplies source and [locked dependency lists](DEPENDENCIES.md). It builds the native library locally. Before distributing any executable, installer or prepared environment, inventory the actual libraries and runtimes, include the required notices and provide source access where applicable. Check the Python runtime, Qt plugins, BLAS and LAPACK binaries, PyTorch components and compiler support libraries individually.

The user supplies the NVIDIA driver. NVRTC is optional and downloaded separately. Consult the [CUDA 12.8.1 EULA and redistributable attachments](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html) for the exact components and conditions before redistributing any NVIDIA files.
