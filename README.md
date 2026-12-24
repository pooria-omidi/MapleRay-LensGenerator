# MapleRay-LensGenerator

**[v0.1.0](https://github.com/XekBao/MapleRay-LensGenerator/tree/v0.1.0)** · [Changelog](CHANGELOG.md) · Windows x64

Generate lens prescriptions on CPU or NVIDIA CUDA, inspect ray paths in a Python desktop app and export verified optical training data.

**Optical scope** — This release supports **infinite-conjugate, centered spherical refractive systems only**. The object is at infinity. All fields and wavelengths share one fixed image plane during verification. Plane interfaces, cemented elements, air gaps and front or internal circular stops are supported. Finite object distances, aspheres, mirrors, tilted or decentered elements and freeforms are unsupported.

[Setup and dependencies](DEPENDENCIES.md) · [Data format and checks](docs/verification.md) · [Source and licensing](NOTICE.md)

![Lens Generator with a five-element lens, three field bundles and a surface prescription](docs/lens-generator.png)

## Quick start

1. Clone this repository into a writable folder on Windows x64. Keep the whole checkout together.
2. Double-click **Start Lens Generator.cmd**. Leave the setup console open during the first run. It downloads a private Python, installs the locked packages and builds the C++ kernels. This can take several minutes.
3. Four designs appear automatically. Select a lens on the left. Click a surface to highlight it, switch to **Spot diagrams** or open **RMS by field**.

First launch needs internet access and about 200 MiB of downloads. You can explore the CPU version without a preinstalled Python, C++ toolchain, CUDA toolkit, optical design application or another repository. The GPU and training writer download separately on first use. Prepared components work offline. See [setup and recovery](DEPENDENCIES.md).

The included **StudioGlass** library contains eight synthetic glasses so the first run is reproducible. For real designs, import a catalog you have permission to use. No manufacturer catalog or training corpus is distributed here.

## Try a design

| Setting | Starting point | Accepted input |
| --- | --- | --- |
| Focal length | 50 mm | 1–2000 mm |
| F-number | f/5.6 | 0.7–64 |
| Half field | 10° | 0–60°, measured from the axis |
| Elements | 5 | 2–8 |
| Groups | Auto | One to three elements per group |
| Aperture stop | Auto | Front or internal, subject to layout |
| Mode | Batch of 4 | Single or 2–100 results |
| Seed | 24681 on launch | Blank for a fresh search, or enter up to nine digits |

Choose **CPU** or **GPU**, then **Generate**. The seed, backend, material data and settings affect the result. The CUDA solver uses a larger candidate population. The UI, orchestration and final MapleRay checks run on the host. CPU mode works without an NVIDIA device.

The search returns candidates that pass the checks. Demanding specifications can produce fewer designs than requested. Try a higher F-number, a smaller half field, more elements or an automatic stop. **Cancel** preserves results already delivered.

| Action | Shortcut or gesture |
| --- | --- |
| Generate, stop | Ctrl+Enter, Esc |
| Inspect the layout | Drag to pan, wheel to zoom, use Fit to reset |
| Change ray display | Choose a field or the F, d or C line |
| Select glass library | Ctrl+M |
| Open a training prescription | Ctrl+O |
| Export selected lens, export batch | Ctrl+E, Ctrl+Shift+E |

[Spot diagrams](docs/spots.png) · [RMS by field](docs/rms.png) · [Material browser](docs/catalogs.png)

## Bring your own glass

Open **Materials → Import catalog…**. Check the Abbe diagram, table and any skipped rows. Select **Use catalog** to save a validated local copy for subsequent searches in this session. Existing results keep their original materials. On restart, the app opens with StudioGlass. Your saved libraries remain available under **Materials**.

- **CSV** accepts UTF-8 data with comma, semicolon or tab delimiters. Start with [StudioGlass.csv](examples/StudioGlass.csv) or **Save template…**.
- **XLSX** reads the active sheet. Put headings on the first row and use numeric values or saved formula results.
- **AGF** supports Schott (1), Sellmeier 1 (2) and Conrady (5). The declared range must cover all four required lines.

For tabulated data use `name,nF,nd,nC,ng`. You can substitute `P_gF` for `ng`. The exporter uses this relative partial dispersion. A table containing only `nd` and `Vd` lacks the required spectral information. See the [material contract](docs/verification.md#glass-data).

## Export and reopen

**Export → Export current lens** or **Export batch** creates a new folder in the chosen destination. On first use the app installs the optional CPU training writer. It checks the exported tensor cache before showing **Open folder**.

The output follows **OpticalSmall-v3 POWER** (`optical.matched.1`). It includes one JSON per lens, the materials used, ray evidence, training features, pair tables and a manifest. **Open** reads compatible spherical POWER, MATCH or Iris JSON files and retraces each lens. Keep review exports separate from admitted training data. The app never trains a model or adds records to a reference dataset.

## Search and optical validation

The CPU and CUDA backends share a five-round annealing controller and refine the selected candidates with damped least squares. A compact MapleRay kernel aims at the physical stop and checks the ray paths before the results appear. See [search methods](docs/search.md) and [ray sampling and acceptance criteria](docs/verification.md).

Max RMS radius is a geometric spot radius in µm. A passing lens is a starting point for design. Evaluate MTF, distortion, illumination, manufacturing tolerances and material availability for your application.

## Check a checkout

Run these commands in PowerShell from the repository root. The first prepares the desktop without opening a window. The second exercises the UI offscreen, generates real lenses, checks the ray arrays and tests material import.

```powershell
& '.\Start Lens Generator.cmd' --prepare
.\.venv\Scripts\python.exe -B -X utf8 .\checks\verify.py --quick
```

Omit `--quick` to test export and read-back. Add `--gpu` for a compatible NVIDIA machine. The tests can install the corresponding optional components.

## Research reference

The combination of population search and local optical refinement was inspired by OptiFusion in [QGSO](https://github.com/LiGpy/QGSO). This project implements its own [annealing controller](engine/anneal.py) with [Barker's acceptance rule](https://doi.org/10.1071/PH650119) and uses the [MapleRay spherical tracer](engine/mapleray.cpp).

Yao Gao, Qi Jiang, Shaohua Gao, Lei Sun, Kailun Yang and Kaiwei Wang. [Exploring Quasi-Global Solutions to Compound Lens Based Computational Imaging Systems](https://doi.org/10.1109/TCI.2025.3545357). *IEEE Transactions on Computational Imaging*, 11, 333–348 (2025). [BibTeX](REFERENCES.bib)

## Contact

For questions, feedback or research collaborations, email Xiangjiang Bao at [xekbao@gmail.com](mailto:xekbao@gmail.com).

## License

[MIT](LICENSE) · Copyright (c) 2026 Xiangjiang Bao. Third-party dependencies and external glass catalogs have their own terms. See [NOTICE.md](NOTICE.md).
