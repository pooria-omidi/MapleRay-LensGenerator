# Macro and telecentric objectives

These three CPU designers build a finite-conjugate objective around one internal circular aperture. Each seed starts with a new glass assignment and a new pair of spherical lens cells. The returned prescription includes its own glass data, so you can remeasure it offline.

| Mode | Intended use | Chief-ray targets | Fixed-geometry displacement checks |
| --- | --- | --- | --- |
| Macro | Close-up imaging | Finite pupils on both sides | Three specimen positions |
| Object telecentric | Dimensional imaging with specimen depth variation | Parallel to the axis in object space | Three specimen positions |
| Double telecentric | Dimensional imaging with specimen and detector placement errors | Parallel on both sides | All nine combinations of three specimen and three sensor positions |

Telecentricity limits changes in image scale. Defocus still broadens the spot. Compare **Scale drift** and **Displaced RMS** separately. A low nominal RMS alone is insufficient for a depth-sensitive measurement.

## First run

Use the bundled synthetic StudioGlass catalog and seed **24681**. The default magnification magnitude is 0.5. A 20 mm diameter object therefore forms an inverted 10 mm diameter image. The fixed sensor check uses a 5.5 mm clear radius, giving 10% margin over the requested radius.

| Input | Default | Range | Definition |
| --- | ---: | ---: | --- |
| Magnification | 0.5 | 0.25–1 | Absolute lateral ratio at the d line |
| Object half-field | 10 mm | 4–15 mm | Maximum height above the axis |
| Working distance | 60 mm | 35–120 mm | Specimen to the first surface vertex |
| Working f-number | 8 | 5.6–16 | Image-side target in air, 1 / (2 NA) |
| Specimen shift | 0.5 mm | 0.05–2 mm | Both signs of axial displacement |
| Sensor shift | 0.125 mm | 0.01–0.5 mm | Double telecentric only, tested in both directions |
| Fit evaluations | 72 | 16–180 | Maximum optimizer function calls for one seed |

The default **8 outer doublets** layout has a cemented pair at each exterior end. From specimen to detector its groups are 2, 1, 1, stop, 1, 1, 2. Seven alternatives offer six through eight pieces, including all-singlet stacks and four cemented pairs. Each cemented interface requires distinct F/d/C indices. A catalog containing both low- and high-dispersion glasses gives the solver more freedom to correct color.

A representative CPU run gave the following values at the defaults. These are examples for that seed and synthetic catalog. Repeated optimization may vary across numerical libraries, compiler builds or changes in catalog order.

| Mode | Nominal RMS radius | Displaced RMS radius | Maximum telecentric tilt | Scale drift |
| --- | ---: | ---: | ---: | ---: |
| Macro | 2.70 µm | 7.38 µm | Inapplicable | 0.2944% |
| Object telecentric | 4.37 µm | 9.02 µm | 0.1440° | 0.0111% |
| Double telecentric | 2.54 µm | 13.15 µm | 0.1015° | 0.0037% |

## Parameters, gates and failures

Changing the optical targets or seed starts a new fit. Changing the displacement controls specifies a new fixed-geometry test. The acceptance gates use full-precision measurements and can be changed on an existing endpoint.

| Default gate | What is measured |
| --- | --- |
| Nominal RMS ≤ 6 µm | Worst geometric RMS radius over both nominal field grids |
| Nominal distortion ≤ 0.2% | Maximum relative deviation from the requested signed image height over nonzero fields |
| Working f-number error ≤ 3% | Relative deviation of the measured axial d-line working f-number |
| Lateral color ≤ 8 µm | Maximum nominal F-to-C centroid distance |
| Chief-ray tilt ≤ 0.15° | Largest chief angle on the required telecentric sides over fields, colors and specimen positions |
| Scale drift ≤ 0.04% | Largest change in fieldwise signed centroid magnification relative to the corresponding nominal field |
| Displaced RMS ≤ 20 µm | Worst RMS of the remaining two or eight positions on both grids |
| Object to sensor ≤ 260 mm | Nominal axial track including the specimen and image gaps |
| Radial ray margin ≥ 0.1 mm | Smallest difference between a clear radius and the largest ray hit at that surface |
| Glass thickness ≥ 0.6 mm | Smallest glass thickness at the vertex or outer rim |
| Air clearance ≥ 0.3 mm | Smallest inter-group clearance, checking the two sides of the iris separately |

Chief-ray tilt and scale drift gates apply to the telecentric modes. Macro reports the corresponding measured angles and drift for comparison. Long working distances may exceed the default track limit. Wide objects, fast cones and large shifts can also exceed the default optical limits.

A gate miss keeps the prescription available for inspection. Physical errors such as overlapping surfaces or aperture clipping prevent acceptance even with relaxed gates. The code counts clipped rays and sensor misses before any screening. Metrics on such an endpoint describe the requested beam including its blocked rays. No clipped subset is substituted. If rays cannot be traced, a named failure replaces the endpoint. The optimizer reaching its evaluation cap simply triggers the same full measurement of its last solution.

## Geometry and measurement

The optical axis is +z from specimen to detector. The first vertex is at zero. The nominal specimen has negative z. A positive specimen distance change moves it further from the lens. A positive sensor change increases detector z. Each refracting surface supplies vertex `z`, signed curvature `c` in inverse mm, clear radius `r` and the medium `after`. Zero denotes air. Positive values are one-based entries in the piece-ordered `glass` list. The iris is separate. Its `after_surface` counts the refracting faces before it.

[The fitter](../engine/vision_fit.py) propagates inward from both ends in height and reduced angle. With required signed magnification −m, the inward paraxial matrices to the stop obey Bᵣ = m Bₗ and Dᵣ = −m Dₗ. A telecentric side has A = 0. The solver closes the two inner powers, the two stop distances and the image gap analytically. Bounded least squares adjusts the remaining geometry against actual refracted rays at four heights and 13 iris targets. The reported trial count includes the additional curvature and thickness perturbations used for the Jacobian.

[The native kernel](../engine/vision.cpp) solves spherical intersections and vector Snell refraction in double precision. Each ray starts on the specimen and aims at a specified point on the physical iris. Every specimen shift requires fresh aiming. The sensor shifts propagate the same exit rays to the displaced plane. The audit keeps all curvatures, gaps, apertures, refractive indices and the nominal sensor position fixed.

[The audit](../engine/vision_review.py) uses equal F, d and C weights at 486.1327, 587.5618 and 656.2725 nm. Each geometric spot uses both transverse coordinates and one common centroid. The quadrature samples equal areas of the physical iris. A separate center ray and rim probes have zero spot weight and participate in the coverage checks.

| Grid | Object heights | Weighted pupil samples | Chief + rim | Wavelengths |
| --- | ---: | ---: | ---: | ---: |
| Repeat | 13 | 5 annuli × 16 azimuths | 1 + 24 | 3 |
| Dense | 21 | 6 annuli × 20 azimuths | 1 + 32 | 3 |

Each design uses 41,202 aimed audit rays. Double telecentric checks 123,606 detector intercepts. The two grids share five heights. The evidence records the maximum RMS discrepancy there, the physical aperture miss distance, per-position field data and the d-line transfer matrix. An independent global-coordinate implementation follows 144 dense-grid rays from the same incident slopes, then reverses their measured exit directions. It compares surface hits, the iris, endpoints and slopes with a numerical tolerance of 10⁻⁷ in mm or dimensionless slope. The native aim limit is 10⁻⁸ mm.

These are sampled geometric checks in air. They omit diffraction, coating loss, radiometric weighting, sensor pixel response, tolerance stacks, housings and fabrication errors. A passing candidate is a starting point for engineering review.

## Python and batch use

Build the project's CPU library through the normal setup, then run the following from the repository root in the project environment. Reading `MODES` requires neither a compiled library nor SciPy. The fit loads SciPy and the native trace on demand.

```python
import sys

sys.path[:0] = ["engine", "app"]
from catalogs import standard
from design_api import NoDesign, gate_failures
from vision import MODES, solve, remeasure

mode = next(m for m in MODES if m.key == "double_telecentric")
params = {p.key: p.default for p in mode.params}
limits = {g.key: g.default for g in mode.gates if g.enabled}
materials = standard().rows
for seed in range(mode.seed, mode.seed + 4):
    try:
        row = solve(mode.key, params, seed, materials)
    except NoDesign as error:
        print(seed, str(error))
        continue
    misses = gate_failures(mode.gates, row["metrics"], limits)
    print(seed, row["metrics"]["rms_um"], row["hard_failures"], misses)
    replay = remeasure(row["prescription"])
    assert replay["metrics"] == row["metrics"]
```

A supplied glass row needs a name, `n` in F/d/C order, `nd` and `vd`. The fitting process never reads a saved prescription. The optional `cancelled` callback stops work between optimizer calls or audit bundles by raising `Cancelled`. Run `python -B checks/test_vision.py` after the library build to check all three modes, replay, imported indices, acceptance limits, clipping, cancellation and seed behavior.
