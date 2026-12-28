# Periscope telephoto

The CPU designer fits a six- or seven-lens spherical objective behind a finite fold. It targets an object at infinity and keeps the detector and its flat cover fixed. Each seed produces one attempt from the selected glass catalog. The bundled **StudioGlass** entries are synthetic.

## Try the controls

Start with seed **24682**, six lenses, 22 mm focal length, F/4.4, a 6.4 × 4.8 mm sensor, 27 mm from the fold to the detector, and 196 trace-fit evaluations. Leave the aperture scale at 1.00. The nominal horizontal, vertical and diagonal angles of view are 16.55°, 12.45° and 20.61°.

| Change | What to inspect |
| --- | --- |
| Choose `mirror`, `coated_prism` or `tir_prism` with the same seed | The same post-stop glass group receives a collimated bundle. The fold clearance and power transmission change. |
| Choose `straight` | The camera occupies the incoming Z direction. Its thickness exceeds the default depth gate. |
| Reduce the mirror scale to 0.74 | The first-surface mirror clips the incoming pupil. A smaller residual spot after clipping cannot rescue the design. |
| Change fold-to-detector distance | The last air space closes this distance during fitting. The detector stays at the requested coordinate. |
| Tighten worst RMS or package depth after solving | The filter reuses measured numbers. The original seed and surfaces stay fixed. |
| Change the seed, focal length, f-number, sensor size, piece count, or catalog | The fitter constructs a new lens. Large or fast combinations can require a larger housing or fail to trace. |

The [default mirror example](periscope.png) produced approximately 2.556 µm worst three-colour RMS, 0.460% distortion, 1.261 µm F–C centroid separation and a 32.41 × 9.56 × 10.16 mm enclosure in the Windows check. The nominal corner RMS was approximately 2.224 µm. The 100% sampled capture in this example refers to geometric rays. The assigned optical power transmission was 87.68%. These numbers describe one synthetic design.

## Optical model

Incoming rays travel along +Z. A 45° planar front reflector or a right-angle prism sends the axial ray along +X. Sensor U points along +Y and sensor V along +Z. The straight control uses U along +Y and V along +X. The table uses signed distance along the nominal path, with zero at the fold. Rectangular entries display their larger clear half dimension. The complete rectangle, surface normals, glass order, world positions, substrate size and clear apertures are available in `prescription`.

The stop radius is the requested focal length divided by twice the f-number. Lens radii, assembly clearances and a physical barrel are set from the entrance pupil and sensor. The fold scale changes the physical mirror and reflector aperture or prism legs. It never rescales the sensor or pixel coordinates. The window, solid fold, barrel and board use conservative world-aligned bounds and a 0.18 mm enclosure allowance on each side. The barrel includes the iris and filter, and ends where the sensor board begins. The quoted depth includes the incident window and housing. The package estimate omits actuators, cables and electronics beyond the board.

The solver splits the front and rear powers into opposing crown/flint contributions using the selected F, d and C indices. It seeds an air-spaced layout, projects the first-order power and colour balance, then minimizes a bounded least-squares merit. The trace budget covers three fitting stages after up to 15 paraxial evaluations. The rear spherical kernel differentiates ray intersections and vector refractions with respect to curvatures and spacings. A separate term pushes peripheral centroids slightly inside the real detector. Coverage and distortion are measured against the unchanged full-size target.

Aperture positions are found by tracing directions forward through the planar elements and intersecting the planes back from the physical iris. The resulting affine map tests the complete circular pupil against each rectangular entrance aperture and the baffle. Post-stop rays intersect the spherical caps, filter and mechanical edges. A separate world-space calculation uses Newton intersections and tangential optical momentum to check 90 selected rays. The two layout views use the d-line paths from this replay.

## Acceptance measurements

- F, d and C wavelengths are 486.1327, 587.5618 and 656.2725 nm. Input weights are equal. The geometric RMS radius uses both transverse directions and a common power-weighted centroid on the fixed plane.
- Ideal image coordinates are the requested focal length times the two incident slopes. The 98% rectangular grid contains the axis, side midpoints and corners. Separate 100% and 102% perimeters test the nominal edges and an outside guard. The guard measures the unwindowed spot and edge mapping. It is excluded from the required active-area capture.
- The coarse check has 97 fields, 4 × 16 weighted pupil sites, 24 rim rays and one chief per wavelength. The dense check has 265 fields, 6 × 19 weighted sites, 40 rim rays and one chief. They use different azimuths and radial quadratures. The checks trace 149,124 rays altogether. Worst RMS includes the guard and uses the worse result of the two checks. All charts show sampled geometric spots in µm, relative to their three-colour centroid.
- **Active sensor capture** is the fraction of all incident pupil area reaching the physical active rectangle. Each of the three colours has one third of the incident weight. Blocked rays and hits outside the rectangle contribute zero. The gate uses the minimum over all inner grid points and nominal perimeter points in both checks. Coating losses are excluded. The evidence reports nominal corners and perimeter separately.
- **Frame bracketing reserve** uses the closest signed distance from the 98% centroids to the inside of the detector and from the 102% centroids beyond the corresponding edges. **Distortion** is the vector displacement from the nominal rectilinear position, divided by its radius after removing the on-axis centroid.
- **Power transmission** includes obscuration, a 0.995 factor per refracting surface and 0.95 per coated reflector. A bare glass-to-air hypotenuse uses unpolarized Fresnel reflection. **Relative irradiance** includes projected pupil area, field solid angle and the sampled image-area Jacobian, relative to the axis.
- **Geometric modulation** uses the magnitude of the weighted complex sum of ray phases at 50 lp/mm along 0°, 90° and both diagonal directions. It is a geometric estimate. Diffraction, coating spectra, ghosts, pixel response, tolerances and manufacturing yield require further work.

Editable gates use unrounded measurements. A complete endpoint that misses a gate can be inspected and filtered again. Physical failures remain ineligible. These include invalid ray travel, obscuration, reversed image mapping, stock or package interference and less than 0.25° reserve above the critical angle in the bare-prism mode.

The fixed mechanical checks include 0.48–3.50 mm center thickness, 0.32 mm minimum stock web, 0.12 mm between relevant parts, a maximum absolute curvature times stock radius of 0.82 and 0.05 mm radial barrel reserve. The repeated pupil checks must agree to 0.12 µm RMS, 0.015 geometric modulation and 0.01 transmitted fraction at their common fields. Configurations without a measurable endpoint are rejected with a reason.

## Standalone check

After installing the desktop dependencies and building the CPU library, run the following from the repository root.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 checks\test_periscope.py
```

The check covers the public solver contract, replay, changed targets and seeds, custom refractive indices, critical-angle failure, aperture clipping, strict filtering, cancellation and finite differences of the native Jacobian. It also retraces the exported nominal corner on a third 10 × 32 pupil grid.

For scripted use, add `engine` and `app` to the Python import path.

```python
from catalogs import standard
from design_api import gate_failures
from periscope import MODES, solve

mode, = MODES
params = {p.key: p.default for p in mode.params}
limits = {g.key: g.default for g in mode.gates if g.enabled}
result = solve(mode.key, params, mode.seed, standard().rows)
reasons = result["hard_failures"] + gate_failures(mode.gates, result["metrics"], limits)
print(result["metrics"]["rms_um"], reasons)
```

Generated designs use only the supplied catalog rows and their F/d/C indices. A custom selection must contain distinct names, descending F/d/C index values above one, and an Abbe spread of at least two units for the split-power initialization.
