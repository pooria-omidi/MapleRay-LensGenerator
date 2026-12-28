# MapleRay Lens Generator

**[v0.2.0](https://github.com/XekBao/MapleRay-LensGenerator/tree/v0.2.0)** · Windows x64 · [MIT](LICENSE) · [Changelog](CHANGELOG.md)

Generate lens prescriptions for optical design experiments and machine learning datasets. Choose a system, set the optical targets and inspect ray paths, spot diagrams and measured performance before exporting a batch. The search uses numerical optimization and ray tracing. It runs locally without trained models.

**New in 0.2.0** — Seven optical systems, parameter sweeps and a batch review table. You can tighten an RMS or distortion limit after a run and immediately see which designs still pass. All seven systems run on CPU. The two spherical modes also support NVIDIA CUDA for the initial search.

[Setup and dependencies](DEPENDENCIES.md) · [Batch controls](docs/batches.md) · [Verification](docs/verification.md) · [Source and licensing](NOTICE.md)

![Periscope telephoto with a folded ray path and six polychromatic spot diagrams](docs/periscope.png)

## Quick start

On Windows x64, run these commands in PowerShell from a writable folder.

```powershell
git clone https://github.com/XekBao/MapleRay-LensGenerator.git
Set-Location MapleRay-LensGenerator
& '.\Start Lens Generator.cmd'
```

For subsequent runs, double-click **Start Lens Generator.cmd** in the project folder. Keep the whole checkout together.

The first launch downloads about 240 MiB, sets up a private Python environment and builds the C++ kernels. Leave the console open while it finishes. CUDA support and the POWER training writer download separately on first use. Prepared components work offline. See [installation and recovery](DEPENDENCIES.md) for disk space, dependencies and offline setup.

The app generates four spherical designs at startup. Click a thumbnail to inspect the prescription. To try another system, choose it under **Optical system**, select **Presets → Load example settings** and click **Generate**.

**StudioGlass** contains eight synthetic glasses. Import a catalog you have permission to use before assessing a design for a particular material. This repository includes no manufacturer catalog or training corpus.

## Optical systems

| Choose | Inputs to start with | What to inspect |
| --- | --- | --- |
| [Infinity · Spherical](docs/verification.md) | 50 mm, f/5.6, 10° half field, 5 elements | Front or internal stop, group powers, field RMS and distortion |
| [Finite · Spherical](docs/verification.md#finite-objects) | 500 mm object distance, 25 mm object height | Front stop, fixed sensor, optional curvature refinement. Experimental |
| [Macro](docs/vision.md) | 0.5×, 60 mm working distance, working f/8 | Nominal blur and object displacement |
| [Object telecentric](docs/vision.md) | 10 mm object half-field, ±0.5 mm axial shift | Object-side chief-ray angle and scale drift |
| [Double telecentric](docs/vision.md) | Add ±0.125 mm sensor shift | Both chief-ray angles and nine specimen/sensor combinations |
| [Periscope telephoto](docs/periscope.md) | 22 mm, f/4.4, 6.4 × 4.8 mm sensor | Mirror or prism fold, package depth, sensor corners and throughput |
| [Anamorphic projection](docs/anamorphic.md) | 16 × 9 mm object, 2× horizontal and 1.5× vertical | Cylindrical and spherical sections, axis focus split, distortion and stretch |

Each solver targets particular layouts. The controls describe search targets. Measurements show what the solver achieved. These modes do not cover arbitrary aspheres, freeforms, tilt or decenter.

## Generate and screen a batch

Use **Single** for one prescription, **Batch** for 2–100 designs at one specification, or **Sweep** to vary one parameter. Sliders and numeric inputs control the search. **Presets** saves the settings, thresholds, budget, seed choice and glass selection fingerprint.

### Try three focal lengths in one run

1. Choose **Infinity · Spherical** and load the example settings. Use **StudioGlass**, **CPU** and seed `24681`. In **Thresholds**, enable **RMS radius** and set it to **10 µm**.
2. Select **Sweep** and request **6** lenses. Open the [range editor](docs/sweep-dialog.png), select **Focal length**, enter **35** and **65** mm and set **Distinct values** to **3**.
3. Click **Apply sweep**, then **Sweep 3 values**. The search requests two designs each at 35, 50 and 65 mm. **Run report → Sweep coverage** shows any shortfalls. Each value keeps its own budget.

![Three focal lengths in one batch with separate target counts](docs/sweep.png)

### Decide which designs to keep

Set **Thresholds** before a run to search for designs that meet your limits. Change them afterwards to rescreen the measured candidates without running the optimizer again. **Run report** keeps the original counts.

In **Review**, sort by a measurement and select rows with Shift or Ctrl. **Reject** excludes designs from export. **Accept** or **Override** keeps a design that passed all required physical checks. **Auto** restores the current thresholds. The [batch guide](docs/batches.md) explains manual decisions and rejection counts.

For example, we generated 100 five-element designs at 50 mm, f/5.6 and a 10° half field using StudioGlass on CPU with seed `24681`. After generation, **19 of 100** met all three additional limits of RMS radius ≤ 3 µm, distortion ≤ 1% and image gap ≥ 5 mm. Clearing the limits restored the full batch.

![Review sorted by RMS after filtering for RMS radius at most 3 µm, distortion at most 1% and image gap at least 5 mm](docs/review.png)

[Thresholds and checks](docs/thresholds.png) · [Run report](docs/run-report.png) · [Finite example](docs/finite.png) · [Double telecentric](docs/telecentric.png) · [Anamorphic](docs/anamorphic.png)

## Try a design at infinity

| Setting | Starting point | Accepted input |
| --- | --- | --- |
| Focal length | 50 mm | 1–2000 mm |
| F-number | f/5.6 | 0.7–64 |
| Half field | 10° | 0–60°, measured from the axis |
| Elements | 5 | 2–8 |
| Groups | Auto | One to three elements per group |
| Aperture stop | Auto | Front or internal, subject to layout |
| Mode | Batch of 4 | Single, Batch or Sweep |
| Seed | 24681 on launch | Blank for a fresh search, or enter up to nine digits |

Choose **CPU** or **GPU**, then **Generate**. The seed, backend, material data and settings affect the result. The CUDA solver uses a larger candidate population. The UI, orchestration and final MapleRay checks run on the host. CPU mode works without an NVIDIA device.

The search returns candidates that pass the checks. Demanding specifications can produce fewer designs than requested. Try a higher F-number, a smaller half field, more elements or an automatic stop. **Cancel** preserves results already delivered.

| Action | Shortcut or gesture |
| --- | --- |
| Generate, stop | Ctrl+Enter, Esc |
| Inspect the layout | Drag to pan, wheel to zoom, use Fit to reset |
| Change ray display | Choose a field or the F, d or C line |
| Select glass library | Ctrl+M |
| Review the batch | Ctrl+R |
| Save or open presets | Ctrl+S, Ctrl+Shift+O |
| Open a training prescription | Ctrl+O |
| Export selected lens, export batch | Ctrl+E, Ctrl+Shift+E |

[Spherical layout](docs/lens-generator.png) · [Spot diagrams](docs/spots.png) · [RMS by field](docs/rms.png) · [Material browser](docs/catalogs.png)

## Bring your own glass

Open **Materials → Import catalog…**. Check the Abbe diagram, table and any skipped rows. Select **Use catalog** to save a validated local copy for subsequent searches in this session. Existing results keep their original materials. On restart, the app opens with StudioGlass. Your saved libraries remain available under **Materials**.

- **CSV** accepts UTF-8 data with comma, semicolon or tab delimiters. Start with [StudioGlass.csv](examples/StudioGlass.csv) or **Save template…**.
- **XLSX** reads the active sheet. Put headings on the first row and use numeric values or saved formula results.
- **AGF** supports Schott (1), Sellmeier 1 (2) and Conrady (5). The declared range must cover all four required lines.

For tabulated data use `name,nF,nd,nC,ng`. You can substitute `P_gF` for `ng`. The exporter uses this relative partial dispersion. A table containing only `nd` and `Vd` lacks the required spectral information. See the [material contract](docs/verification.md#glass-data).

## Export and reopen

| Output | Available in | What you get |
| --- | --- | --- |
| Accepted prescriptions (JSON) | All seven systems | Prescriptions, optical measurements and review decisions. Finite spherical export is experimental. |
| Review log (JSON) | All seven systems | Inspectable candidates, including rejections, threshold failures and manual decisions |
| Run report (JSON) | All seven systems | Original requests, search costs, acceptance counts and sweep coverage |
| [OpticalSmall-v3 POWER](docs/verification.md#training-exchange) | Infinity · Spherical | One JSON per lens, glass data, ray evidence, training features, pair tables, verified tensor caches and a manifest |

Use **Export** to save the current accepted lens, the accepted batch or a review log. The standalone JSON options work without the training writer. Use **Run report → Save run JSON** to record the search itself.

**Open** reads compatible spherical POWER, MATCH or Iris training records and retraces each lens. Use **Presets → Open preset** to restore search settings. The standalone prescription and report files are for offline analysis.

For training, keep related prescriptions together when splitting your dataset. The number of accepted lenses can exceed the number of independent optical structures. The app never adds exports to a training set automatically.

## Search and optical validation

The two spherical modes use a [five-round annealing search and damped least squares](docs/search.md). The MapleRay subset aims at a physical stop and [rechecks rays on multiple grids](docs/verification.md). The five application-specific solvers use their own CPU ray models and merit functions. Their documentation describes the sampling grids and hard checks.

RMS means geometric RMS spot radius in µm. A passing prescription is a nominal starting point. Check diffraction, tolerances, illumination and material availability for the actual application before fabrication.

## Check a checkout

Run these commands in PowerShell from the repository root. The first prepares the desktop without opening a window. The second exercises the UI offscreen, generates real lenses, checks the ray arrays and tests material import.

```powershell
& '.\Start Lens Generator.cmd' --prepare
.\.venv\Scripts\python.exe -B -X utf8 .\checks\verify.py --quick
```

The [batch test instructions](docs/batches.md#reproduce-the-checks) cover all seven systems, sweeps, presets, review decisions and JSON exports. Omit `--quick` from the verification command to test POWER export and read-back. Add `--gpu` on a compatible NVIDIA machine. These checks can install the corresponding optional components.

## Research reference

The combination of population search and local optical refinement was inspired by OptiFusion in [QGSO](https://github.com/LiGpy/QGSO). This project implements its own [annealing controller](engine/anneal.py) with [Barker's acceptance rule](https://doi.org/10.1071/PH650119) and uses the [MapleRay spherical tracer](engine/mapleray.cpp).

Yao Gao, Qi Jiang, Shaohua Gao, Lei Sun, Kailun Yang and Kaiwei Wang. [Exploring Quasi-Global Solutions to Compound Lens Based Computational Imaging Systems](https://doi.org/10.1109/TCI.2025.3545357). *IEEE Transactions on Computational Imaging*, 11, 333–348 (2025). [BibTeX](REFERENCES.bib)

## Contact

For questions, feedback or research collaborations, email Xiangjiang Bao at [xekbao@gmail.com](mailto:xekbao@gmail.com).

## License

[MIT](LICENSE) · Copyright (c) 2026 Xiangjiang Bao. Third-party dependencies and external glass catalogs have their own terms. See [NOTICE.md](NOTICE.md).
