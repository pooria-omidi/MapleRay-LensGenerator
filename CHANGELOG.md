# Changelog

The [VERSION](VERSION) file sets the desktop version. Git tags use the form `vMAJOR.MINOR.PATCH`. To reproduce a specific version, check out its tag.

## [0.2.0](https://github.com/XekBao/MapleRay-LensGenerator/tree/v0.2.0) — 2026-12-28

This release expands the desktop app from one optical system to seven. You can now generate a batch across several values of a parameter, change acceptance thresholds without rerunning the search and export only the prescriptions you keep.

- Add macro, object telecentric, double telecentric, periscope telephoto and anamorphic projection designers. Each uses the active glass catalog and a native CPU ray model.
- Add parameter sliders, reusable presets and one-dimensional sweeps with per-value budgets and shortfall counts.
- Review measured designs in a sortable table, apply thresholds to an existing batch and keep manual decisions in a separate log. Physical failures stay locked.
- Add d-line chief-ray angle, distortion, track and image-gap limits to the spherical designers.
- Add optional geometry and RMS checks with live values for the selected result.
- Compare group and system paraxial matrices, powers and focal lengths.
- Summarize topology and geometry diversity. Optionally skip similar candidates within a batch.
- Inspect solver progress, rejection counts and per-lens DLS trajectories on CPU and CUDA. Save a separate run JSON.
- Refine finite spherical designs at the requested object distance with a fixed front stop, focal length and paraxial magnification. Keep a separate experimental JSON export.
- Preserve the infinity POWER writer. Add standalone accepted-design JSON and pin SciPy 1.15.2 in the desktop installation.

## [0.1.0](https://github.com/XekBao/MapleRay-LensGenerator/tree/v0.1.0) — 2026-12-24

Initial public version for Windows x64.

- Generate single prescriptions or batches of up to 100 lenses on CPU or NVIDIA CUDA.
- Design centered, infinite-conjugate refractive systems with 2–8 elements and spherical or plane surfaces.
- Inspect MapleRay ray paths, prescriptions, spot diagrams and field-dependent RMS radii.
- Import AGF, CSV and XLSX glass catalogs.
- Export OpticalSmall-v3 POWER data with ray evidence and verified tensor caches.
