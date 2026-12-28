# Data and verification

[Quick start](../README.md) · [Setup](../DEPENDENCIES.md) · [Source terms](../NOTICE.md)

This page describes **Infinity · Spherical** and **Finite · Spherical**. For application-specific geometry and gates, see [macro and telecentric](vision.md), [periscope](periscope.md) and [anamorphic](anamorphic.md). The [batch guide](batches.md) covers shared controls and data files.

## What the viewer measures

In **Infinity**, search proposes a coaxial prescription at infinity in air, with a physical front or internal stop. It samples spacing and optimizes curvature and a common image location. A result is traced at its fixed image plane. The CPU backend starts with 192 proposals per search, the NVIDIA backend with 512. Search quality can vary with the device, seed, library and requested layout.

The CPU and GPU searches feed the same C++ MapleRay verification path. The [specialized tracer](../engine/mapleray.cpp) uses physical stop aiming and traces the actual meridional rays displayed in the viewer. The three field colors in the layout represent angles or object heights at one selectable wavelength. In the **Spot diagrams** panel the colors distinguish wavelengths.

![Spot diagrams from a generated lens](spots.png)

| Optical check | Sampling per candidate |
| --- | --- |
| Main field sweep | 21 fields × 3 wavelengths × 128 equal-area pupil samples |
| Rotated pupil | 11 fields × 3 × 97 samples with a different angular phase |
| Five-field check | 5 fields × 3 × 48 samples |
| Pupil boundary | 41 fields × 3 × 32 rim samples and one center sample per field and line |
| Layout paths | 3 fields × 3 × 7 meridional rays |

All 16,107 requested traces must reach the detector, with stop aiming error at most 1e-8 mm. This is geometric pupil coverage. It does not measure energy transmission, absorption or coating efficiency. The solver checks positive back focal length, surface clearance of at least 0.08 mm and image clearance above 0.1 mm.

For each field take the centroid of all F, d and C image hits together, then compute the square root of their mean squared distance from that common centroid. The main plot uses the 21-field sweep in µm. **Max RMS radius** and the RMS filter use the largest RMS across the three field grids. Hover over the metric for all three values. The main, five-field and rotated sweeps must each stay at or below 25 µm. The extra rim check guards against missed clipping. In Infinity mode the CUDA path also compares its dense and five-field maxima with MapleRay within 1e-5 µm.

![Worst-field RMS and sampled field curve](rms.png)

## Finite objects

Select **Finite · Spherical** for the experimental finite mode. Distance s is positive from the first lens vertex toward the object. Object height ranges from zero to the entered positive value. The nominal F-number is EFL divided by entrance pupil diameter. It does not include a finite-conjugate working F-number correction. The UI requires s ≥ 2 EFL and height ≤ s/2. These input bounds do not guarantee a result.

The CPU or CUDA search supplies a spherical front-stop seed. Its angular field includes a pupil margin. The d-line system matrix maps (height, nθ) between the bounding vertices. The paraxial image gap is −(As+B)/(Cs+D) and lateral magnification is 1/(Cs+D). The tracer launches rays from actual object points through samples on the physical stop. Seven object heights, three colors and 32 pupil samples per color fit one additional axial sensor shift by least squares about each field's common centroid. Curvatures and spacings stay fixed during this first step.

When **Refine at finite distance** is checked, the [CPU refinement](../app/finite.py) then varies the interior curvatures for up to ten damped steps. It solves the first and last powers for the seed's C and D matrix entries. This keeps focal length and paraxial magnification fixed. A trial may fit a common sensor shift but cannot move individual field or wavelength planes. A step must improve both total squared error and worst-field radius on the 7 × 3 × 32 fitting grid. A failed step can leave the design unchanged.

The refocused seed and fitted alternative are both eligible for final verification. Among evaluable designs the app prioritizes mandatory checks, active thresholds and then the lowest maximum RMS over the three grids. Those grids participate in this choice, so they are not independent test data for downstream model evaluation. The final CPU verification repeats the table above with linear object heights instead of angles. GPU seed checks do not certify the refocused lens.

Finite export uses `lensgenerator.finite.1`, with the prescription, glass values, first-order properties, measured RMS, checks and seed trajectory. It has `experimental=true` and `auto_include=false`. It is separate from POWER. Finite and run files may contain selected glass data. Check catalog permissions before sharing.

## Constraints and diversity

The built-in clearance and tracing checks always apply. Set limits under **Thresholds** or open **More…** for the full table and the option to skip similar layouts. Optional thresholds screen candidates after measurement. **Starter limits** are editable examples. Evaluate manufacturing tolerances separately.

- **Max distortion** uses the d-line ray through the center of the physical stop at 41 field positions. It compares actual image height with EFL × tan(half field at that position) at infinity and signed paraxial magnification × object height at finite distance. The displayed result is the largest absolute percentage deviation, excluding ideal heights within 1e−10 mm of zero. An axial-only design has no distortion test.
- **Max chief-ray angle** is the largest angle to the sensor normal for the same d-line rays. Total track runs from the first vertex to the sensor. Image gap runs from the last vertex to the sensor. The latter can differ from paraxial back focal length.
- Center thickness uses vertex separation. Edge thickness uses the smaller clear semi-diameter. The thickness ratio takes the larger of CT/ET and ET/CT. Diameter/CT uses twice the larger clear semi-diameter. No allowance for a bevel or mounting rim is included.
- Air gap compares adjacent air-spaced lens faces. A single group has no air-gap check. Stop clearance compares the physical stop with every face. For spherical surfaces the minimum axial separation occurs on axis or at the common rim. These values are axial clearances.
- The surface limit bounds |curvature| × clear radius. The RMS limit uses the maximum of all three verification sweeps.
- A layout such as `2·1·2 / S3` has three groups and a stop after three elements. Within each topology, the first compatible class receives a design when all members satisfy maximum absolute differences ≤ 0.05 for c × EFL and ≤ 0.004 for vertex and stop positions relative to the first vertex divided by EFL. This incremental grouping depends on order. It ignores material differences. Effective class count is 1/Σp² using retained class shares p. It measures geometric diversity within the run, independent of any training-family labels.

## Run JSON

`lensgenerator.run.1` stores settings, seed, elapsed time, completed search batches, overlapping rejection counts and the retained designs. A batch may stop checking candidates early when it fills its quota. Counts describe observed checks and do not partition all starts. The annealing log records the initial population and five rounds, including feasible archive size, accepted moves and best log loss.

Each retained design has 43 DLS rows, starting at iteration zero. A row contains all free c × EFL values, the focus shift divided by 0.06 EFL, normalized squared loss, objective calls, accepted steps and damping. The solver determines the last curvature from EFL. Loss uses the search grid. The displayed RMS uses the independent verification grid. In finite mode this trajectory describes the seed, with the subsequent sensor shift and any retained finite refinement recorded separately. A run with no accepted designs can retain the previous selection. **Review rejected** loads measured candidates from the latest report when available.

## Glass data

![Interactive Abbe diagram and glass table](catalogs.png)

Use refractive indices relative to air, with wavelength in nm. The glass's reference line is d. Only F, d and C are used for the ray sweep. The g line supplies a training feature.

| Line | Wavelength | CSV / XLSX heading |
| --- | ---: | --- |
| F | 486.1327 | `nF` |
| d | 587.5618 | `nd` |
| C | 656.2725 | `nC` |
| g | 435.8343 | `ng` |

Start with the [synthetic CSV](../examples/StudioGlass.csv). The glass name is required. The optional `Vd` is checked against `(nd - 1) / (nF - nC)`. If you supply `P_gF` instead of `ng`, the reader calculates `ng = nF + P_gF × (nF - nC)`. It never infers a spectrum from the Abbe number alone.

Additional input options and checks

- Use the active XLSX sheet. The workbook reader takes cached numeric values and reads at most 48 columns. The project-specific CDGM workbook layout recognizes preferred and standard rows.
- For dispersion models provide `name,model,min_um,max_um,coefficients_json`. Use three coefficients for Conrady and six for Schott or Sellmeier1. In CSV, quote the JSON array. Wavelength limits are in µm.
- The AGF reader takes the NM, CD and LD records for formula numbers 1, 2 and 5. It understands UTF-8, UTF-16 and legacy Western text. See the [AGF format reference](https://ansyshelp.ansys.com/public/views/secured/zemax/v26103/en/opticstudio_user_guide/OpticStudio_Help/topics/The_AGF_BGF_File_Formats.html).
- Normal dispersion is required, with `ng > nF > nd > nC > 1`. The importer checks for finite values, range coverage, coefficient consistency, poles, duplicate names and inconsistent nominal values. Supported files are up to 12 MB and 10,000 material records. The unpacked workbook limit is 40 MB.
- Inspect skipped rows before accepting a library. Materials are drawn only from the selected catalog. A narrow library can constrain the search. Imported catalogs are stored under `catalogs/` by source digest, without the original file path. The active selection applies to subsequent searches in this session.
- The synthetic demo is identified by `provenance.generator.demo_catalog` in new exports. A false or missing marker does not certify a manufacturer's data. Check the source and revision yourself.

## Training exchange

Every successful export creates a separate `LensGenerator_YYYYMMDD_HHMMSS_ffffff` directory. Files are staged in the chosen destination, checked, then renamed together. A rejected candidate, tensor mismatch, duplicate lens or condition split conflict prevents a verified export.

| Path | Contents |
| --- | --- |
| `dataset.yaml` | YAML 1.2 in JSON syntax, schema `optical.matched.1` and model `OpticalSmall-v3 POWER` |
| `train/*.json`, `valid/*.json` | One physical prescription, specifications, metadata, provenance and optical measurement per file |
| `cache/*.npz` | Tensor shards grouped by split, stop and material source. At most 64 lenses per shard |
| `evidence/<id>/mapleray.npz` | Main image coordinates in mm, layout paths in (z, y) mm, three RMS sweeps in µm and maximum stop error |
| `materials/*.csv` | Only the glass rows referenced by the exported records. Can be reimported as a separate catalog |
| `pairs_train.csv`, `pairs_valid.csv` | Compatible pair indices within each split. A small batch may have no pairs |
| `quality.json`, `manifest.json` | Counts, review status, feature recipe, file digests and material references |

Generated samples go into `train`. An imported validation record retains its split. A condition cannot appear in both splits in a single export. The writer verifies the main image array shape `(21, 3, 128, 2)` and recomputes RMS from it. It reads the completed shards with the training reader and checks lens identities and the 42- and 21-wide tensors. These exports are marked `review_only`. Admission to any reference dataset needs a separate review.

## Reproduce the checks

Use a prepared checkout as described in the [README](../README.md#check-a-checkout). The commands below run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s checks -v
.\.venv\Scripts\python.exe -B -X utf8 .\checks\verify.py --quick
.\.venv\Scripts\python.exe -B -X utf8 .\checks\verify.py
```

The unit tests check the [annealing rule](search.md#annealing), repeatability and ray intersections with known optical behavior. The quick run drives the GUI offscreen, generates four lenses on the CPU and tests CSV, XLSX and AGF import with synthetic data. The full run also exercises cancellation, invalid inputs, single and batch exports, evidence digests, training cache read-back and reopening. It can install the optional training writer.

| Additional option for `checks/verify.py` | Effect |
| --- | --- |
| `--gpu` | Repeat catalog checks on NVIDIA CUDA. Requires the optional GPU component and a suitable driver. |
| `--catalog PATH` | Test another local glass catalog. Repeat the option for multiple files. |
| `--screens` | Save local screenshots under `screens/` and `preview.png`. |
| `--training PHASE1` | Check the train and valid folders under `u3_power_20261223`, `u3_match_20261223` and `u3_iris_20261223` in a maintainer's reference directory. |

The last option reads two training and two validation records from each source. The public tests use temporary outputs and require no reference data. Use the full run for `--gpu`, `--catalog` and `--training`.

## Local validation results

A Windows x64 comparison used 244 existing prescriptions with two to eight elements, 62 front stops and 182 internal stops. The sample comprised four earlier demonstration lenses and 40 evenly spaced records from each of the six reference splits. The same rays were traced with the earlier MapleRay adapter and the specialized kernel. Both Zig and MSVC builds passed all 3,930,108 rays per build. The reference inputs and earlier implementation are private and are excluded from this checkout.

| Quantity | Largest observed absolute difference or error |
| --- | ---: |
| Any intersection coordinate compared with the earlier tracer | 4.39 × 10⁻¹⁰ mm or less |
| Sensor x or y compared with the earlier tracer | 9.88 × 10⁻¹² mm or less |
| Geometric RMS compared with stored measurements | 2.06 × 10⁻⁹ µm or less |
| Distance to the target stop point | 7.03 × 10⁻¹³ mm or less |

In the separate 12-record export check, all prescriptions and splits survived a round trip. The largest absolute field RMS difference was 1.09 × 10⁻⁹ µm or less. All eight POWER and MATCH tensor hashes matched the originals. The Iris inputs had no reference tensor hash. These comparisons characterize the tested prescriptions. They do not establish error bounds for arbitrary lenses.
