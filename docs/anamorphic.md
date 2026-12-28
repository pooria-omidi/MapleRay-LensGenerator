# Anamorphic projection

This mode designs a finite relay with independently specified X and Y magnifications. All eight elements are air spaced. A circular stop sits between elements four and five. A single flat screen receives the whole rectangular image in all three colors.

The default object is 16 × 9 mm. X magnification 2 and Y magnification 1.5 give a 32 × 13.5 mm inverted image. The screen includes another 0.5 mm on each side. For a first run choose **Anamorphic projection**, leave the synthetic example catalog selected and use seed **24681**.

## Settings

| Input | Default | Supported values |
| --- | ---: | --- |
| `object_width_mm` | 16 | 10–20 mm, full width |
| `object_height_mm` | 9 | 6–12 mm, full height |
| `magnitude_x` | 2 | 1.6–2.4 |
| `magnitude_y` | 1.5 | 1.2–1.9 |
| `object_na` | 0.043 | 0.030–0.052 |
| `layout` | hybrid | hybrid or crossed |

Magnification inputs are positive. The signed paraxial magnifications are negative on both axes. Object NA is the geometric mean of the two axial d-line numerical apertures in air. A circular physical stop can subtend different angles in X and Y. The measured cardinal NAs are recorded for every wavelength.

- **Hybrid** alternates cylindrical pairs powered in X with spherical pairs. Reduced d-line distance is 500 mm.
- **Crossed** alternates X-powered and Y-powered cylindrical pairs. Its 560 mm reduced distance helps control oblique astigmatism. A useful smaller object is 14 × 8 mm.

Reduced distance is the sum of axial vertex spacings divided by the refractive index in each interval. The physical object-to-screen distance must stay at or below 600 mm. Both layouts reserve a 15.8 mm front clear radius. The rear clear radius starts at 16.5 mm and grows by 1.1 mm for each millimeter of horizontal image half-width above 16 mm. These sizes are fixed before the solve.

## Running a batch in Python

Use the release environment and the repository root. Build the CPU library once with `python engine/build_cpu.py`. The mode descriptor can be inspected before building. Run `python checks/test_anamorphic.py` to exercise both layouts, the independent trace, custom materials, clipping and gate handling.

```python
import sys
sys.path[:0] = ["engine", "app"]

from anamorphic import MODES, solve
from catalogs import standard
from design_api import NoDesign, gate_failures

mode = MODES[0]
params = mode.parameters({p.key: p.default for p in mode.params})
limits = {g.key: g.default for g in mode.gates if g.enabled}
limits["rms_um"] = 6.0
materials = standard().rows
records = []

for seed in range(mode.seed, mode.seed + 4):
    try:
        result = solve(mode.key, params, seed, materials)
    except NoDesign as error:
        records.append({"seed": seed, "error": str(error)})
        continue
    misses = gate_failures(mode.gates, result["metrics"], limits)
    accepted = not result["hard_failures"] and not misses
    records.append({"seed": seed, "accepted": accepted,
                    "misses": misses, "endpoint": result})
```

Every call attempts one seed. The random choices cover materials, lens bending, thicknesses, air spaces and group positions. Use the same ordered material rows and software build to reproduce a run. The optional `cancelled` callback is polled between evaluations and audit passes. A true value raises `design_api.Cancelled`.

An imported catalog supplies rows with `name`, `nd`, `vd` and `n` in F, d, C order. The solver uses the three indices in air and checks consistency with nd and Vd. The catalog needs at least two rows with at least 10 Abbe units between the largest and smallest Vd. The high-V and low-V ends supply complementary glasses for each pair. Synthetic examples illustrate the calculations and imply no stock availability.

## How a result is measured

The paraxial construction solves two anchor powers on each axis to enforce the two finite conjugates and signed magnifications. Each iteration then traces skew rays through actual cylindrical and spherical surfaces. The C++ kernel intersects the physical surface, applies vector refraction and adjusts both launch slopes until the ray reaches its specified stop coordinate. Its image derivatives include the change in the aimed launch direction.

The bounded fit uses up to 58 and 92 evaluations on two progressively larger ray grids. Its merit includes common-centroid spot size, image position, F-to-C color, geometry and regularization. Reaching the evaluation budget is logged separately from physical validity and user thresholds.

The main check covers 9 × 9 object points across the full rectangle, including all corners. For each point and each of F, d and C (486.1327, 587.5618 and 656.2725 nm) there are 144 integration sites, one chief ray and 32 rim probes. The integration uses six Gauss–Legendre nodes in squared stop radius and 24 azimuths. Equal spectral weights and uniform physical stop area define the geometric average. The extra chief and rim probes check aperture and aim, with zero weight in spot statistics.

A separate NumPy path reconstructs the exported surfaces in global coordinates. It solves sag by iteration, uses tangent-plane optical momentum and aims with a two-coordinate secant update. Its 5 × 5 field subset uses 80 integration sites from five nodes in linear radius with the area factor, plus one chief and 24 rim probes. A further 229 common rays are compared directly and traced in reverse. These are sampled checks. They cannot certify every unsampled field and direction.

### Adjustable gates

| Metric | Default | Definition |
| --- | ---: | --- |
| `rms_um` | ≤ 12 µm | Largest two-axis RMS radius about a shared F/d/C centroid |
| `fc_um` | ≤ 15 µm | Largest separation between F and C centroids |
| `distortion_pct` | ≤ 0.25% | Norm of the centroid error vector after dividing each component by the corresponding ideal image half-size |
| `stretch_pct` | ≤ 0.30% | Largest relative error of the X/Y scale ratio where both object coordinates are nonzero |
| `scale_error_pct` | ≤ 0.25% | Largest individual relative scale error, skipping each zero denominator |
| `focus_split_mm` | ≤ 1 mm | Largest separation of the X and Y minimum-variance planes |
| `axis_split_mm` | ≤ 0.40 mm | Same focus separation at the axial object point |
| `geometric_modulation` | ≥ 0.70 | Smallest magnitude of the geometric spot Fourier component at 10 lp/mm over both directions and all fields |

The gates use full-precision values from the 81-field main grid. Scale and distortion use image coordinates relative to the on-axis centroid. Best-focus positions are diagnostics computed from the covariance of ray positions and outgoing slopes. Every RMS value stays at the same screen. A result that misses a gate retains its prescription and measurements for re-screening.

### Fixed checks

- Each glass has at least 1 mm axial stock and at most 15 mm center thickness. Air clearance is at least 0.50 mm, with at least 2 mm on either side of the thin stop plane. Clear radius divided by absolute powered radius stays at or below 0.82. Object and image distances are at least 55 and 110 mm.
- The d-line matrix on each axis must meet the specified magnification to 1e-7, have an imaging B term within 1e-6 mm of zero and unit determinant to 1e-9.
- Both ray grids must aim within 1e-7 mm, retain 0.20 mm lens-edge margin, travel forward with at least 0.35 mm axial steps and fit on the screen. The measured d-line axial NA may differ from the requested mean by at most 0.0015. Launch NA relative to the optical axis is limited to 0.16.
- Independent and reciprocal positions must agree to 1e-6 mm and the reciprocal slopes to 1e-7. Across the 25 common fields, the RMS discrepancy must stay within 0.45 µm and stretch discrepancy within 0.015 percentage points.

A physically invalid endpoint has a nonempty `hard_failures` list or raises `NoDesign` if evaluation cannot finish. Loosening the gates leaves the fixed checks intact. For a clipped endpoint the stored spot coordinates are diagnostic extrapolations. The main clipped-ray count is under `evidence.primary.clipped_rays`.

## Reading a prescription

The first surface vertex is at zero, and light travels toward positive Z. All lengths are in mm unless labeled otherwise. A positive radius has its center toward positive Z. X-powered cylinders have their cylinder axis along Y. Each row of `prescription.sequence` carries both signed curvatures in inverse mm, a circular clear radius, vertex Z, spacing to the next plane and the three refractive indices after the surface. The stop occupies its own row. The object and screen are separate planes.

The two meridional views show d-line chief and marginal rays. The displayed spot samples are thinned for plotting. The full 81-field summaries, including signed magnifications and masks for undefined scale ratios, are in `evidence.field_grid`. To replay a ray from a saved endpoint, use the exported prescription directly.

```python
from anamorphic_verify import launch

rx = records[0]["endpoint"]["prescription"]
traced, radial_margin_mm, sag_error_mm = launch(
    rx, [[8.0, 4.5]], [[0.4, -0.3]], [1]
)
print(traced[0, :2], radial_margin_mm)
```

The rows passed to `launch` are paired object XY in mm, normalized stop XY and wavelength index (F = 0, d = 1, C = 2). A negative radial margin indicates clipping.

The physical checks cover ideal centered surfaces and axial stock over the specified clear disks. They omit normal-thickness manufacturing tolerances, mounts, finite stop-wall thickness and alignment errors. The calculations omit diffraction, coatings, radiometry, polarization and detector response. Geometric transfer describes the spot distribution only.
