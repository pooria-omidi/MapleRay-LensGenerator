# From a design request to a lens

[Quick start](../README.md) · [Optical checks](verification.md) · [Bibliography](../REFERENCES.bib)

The seed search produces centered, spherical, infinite-conjugate prescriptions. [Finite · Spherical](verification.md#finite-objects) adds refocusing, optional curvature refinement and finite-ray verification. A field angle defines a collimated incident bundle in air. All wavelengths and fields share one image plane for a given prescription. The search can vary this plane during refinement. The final measurement holds it fixed.

This chapter covers the two spherical seed searches. The application-specific CPU methods are documented separately for [macro and telecentric imaging](vision.md), [folded telephoto](periscope.md) and [anamorphic projection](anamorphic.md).

## Population

Each search round selects a layout, glass assignments, thicknesses, air gaps and an aperture stop. A group contains one to three elements. Cemented neighbors share one refracting surface. An internal stop sits in an air gap. The CPU samples 192 initial prescriptions and CUDA samples 512. CUDA also steers a subset of eligible groups toward target paraxial powers.

For a system of `d` refracting surfaces, the search stores axial positions in units of the requested focal length and curvatures multiplied by that length. It solves for the last surface curvature at the d line to meet the focal length. The remaining `d − 1` curvatures are free. A separate variable shifts the sensor from the paraxial image.

## Annealing

[engine/anneal.py](../engine/anneal.py) implements the shared `barker-1` search. Each backend evaluates the same optical objective. At each of three fields it traces 12 pupil samples for each of the F, d and C lines and subtracts the common field centroid. The loss `L` is the sum of squared transverse residuals across these 108 rays.

1. Start one chain per prescription. For feasible states use energy `E = log(max(L, tiny))`, where `tiny` is the smallest positive normal float64 value. Energy differences express loss ratios. Invalid geometry, incomplete traces, negative losses and nonfinite values are infeasible.
2. Cool geometrically from 0.32 to 0.018 in five rounds. Hold the glasses, vertex positions and focus parameter fixed. Use separate seeded random streams for moves and decisions.
3. In rounds 1, 3 and 5 perturb each free curvature with independent Gaussian noise of standard deviation `0.22 × sqrt(T)`. In rounds 2 and 4 add one shared offset to the two free faces of a randomly chosen element. This preserves their curvature difference. Its standard deviation is 1.6 times larger. If no pair is eligible, use the independent move.
4. For two feasible states use [Barker's rule](https://doi.org/10.1071/PH650119) with `P(move) = 1 / (1 + exp((E_trial − E_current) / T))`. Comparing the energy difference with a scaled logistic random variate avoids an exponential in the implementation. Equal energies have a 50% chance to move. A feasible trial always replaces an infeasible state. An infeasible trial never advances the chain.
5. Save the lowest-loss feasible trial from each chain, including trials the chain declined to visit. Rank the saved trials by energy and take distinct ordered glass assignments first. Fill any open places with the remaining best trials. The CPU keeps up to 12 prescriptions and CUDA keeps up to 32.

A seed repeats the search for the same implementation, device and catalog. Changes in the backend, numerical libraries, source or input order can change the results.

## Refinement and verification

The selected prescriptions receive 42 damped least-squares iterations. These adjust the free curvatures and focus parameter. The solver recomputes the last curvature, stop radius and clear apertures at each evaluation. It retains a step only if the loss decreases. CUDA also evaluates the resulting prescriptions on five-field and 21-field pupil grids.

The final [MapleRay kernel](../engine/mapleray.cpp) checks each candidate on the CPU using double-precision coordinates in mm. For a front stop, the requested point on the stop fixes the incident ray directly. For an internal stop, the paraxial transfer matrix seeds a two-coordinate Newton solve. Analytic derivatives propagate through each preceding refraction. The final trace checks every circular aperture and records the intersections through the sensor. A failed aim or ray rejects the candidate. See [acceptance criteria](verification.md#what-the-viewer-measures).

## Research background

The population and local refinement strategy draws on the OptiFusion stage of [Gao et al., IEEE TCI (2025)](https://doi.org/10.1109/TCI.2025.3545357) ([open preprint](https://arxiv.org/abs/2404.19201)). This project implements a lens search with its own proposal schedule, logarithmic energy and archive. It does not reproduce the entire QGSO method or train a reconstruction network.

The logistic acceptance rule comes from [A. A. Barker, Australian Journal of Physics (1965)](https://doi.org/10.1071/PH650119). The schedule and cutoffs here are engineering choices for this generator. A passing candidate offers a starting point for further optical design. The search does not guarantee a global optimum.
