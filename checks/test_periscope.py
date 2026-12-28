# SPDX-License-Identifier: MIT
"""Physical and batch-contract checks against the public native library."""
from pathlib import Path
import json
import sys
import unittest

import numpy as np

HOME = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HOME/"engine"), str(HOME/"app")]
from catalogs import standard
from design_api import Cancelled, NoDesign, gate_failures
from systems import validate_endpoint
from periscope import MODES, solve
from periscope_audit import measure
from periscope_fold import aim, assembly
from periscope_lens import Objective, trace
from periscope_view import _world


MODE, = MODES
PARAMS = {p.key: p.default for p in MODE.params}
LIMITS = {g.key: g.default for g in MODE.gates if g.enabled}


def run(seed=MODE.seed, catalog=None, **changes):
    values = MODE.parameters({**PARAMS, **changes})
    data = solve(MODE.key, values, seed, standard().rows if catalog is None else catalog)
    return validate_endpoint(MODE, data)


def arrays(rx):
    faces = [s for s in rx["sequence"] if "signed_curvature_per_mm" in s]
    return (np.array([s["signed_curvature_per_mm"] for s in faces] +
                     [faces[0]["z_from_stop_mm"]] + [s["distance_to_next_vertex_mm"] for s in faces]),
            np.array([s["n_after_FdC"] for s in faces]), np.array([s["clear_radius_mm"] for s in faces]))


class Periscope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nominal = run()

    def test_public_contract_and_threshold_filter(self):
        a = self.nominal
        self.assertEqual(a["hard_failures"], [])
        self.assertEqual(gate_failures(MODE.gates, a["metrics"], LIMITS), [])
        self.assertEqual(gate_failures(MODE.gates, a["metrics"], {"rms_um": .01}), ["rms_um"])
        self.assertEqual(a["hard_failures"], [])
        self.assertIn("Stop", [s["name"] for s in a["table"]])
        self.assertEqual(a["table"][-1]["name"], "Detector")
        self.assertEqual(len(a["views"]), 2)
        self.assertGreaterEqual(len(a["fields"]), 3)
        for field in a["fields"]:
            self.assertTrue(all(0 < len(samples) <= 128 for samples in field["spots_um"]))
        self.assertEqual(a["evidence"]["repeat"]["common_fields"], 97)
        self.assertLess(a["evidence"]["repeat"]["rms_um"], .12)
        self.assertEqual(a["metrics"]["sensor_capture"],
                         min(min(s["inside_geometric_capture"], s["at_nominal_perimeter_capture"])
                             for s in (a["evidence"]["coarse"], a["evidence"]["dense"])))
        self.assertEqual(a["metrics"]["rms_um"],
                         max(a["evidence"][k]["root_mean_square_um"] for k in ("coarse", "dense")))
        self.assertEqual(max(field["rms_um"] for field in a["fields"]), a["metrics"]["rms_um"])
        for replay in a["evidence"]["ray_replay"].values():
            self.assertEqual(replay["trace_count"], 45)
            self.assertLess(replay["max_image_error_mm"], 1.e-7)
            self.assertLess(replay["max_surface_error_mm"], 1.e-7)
            self.assertLess(replay["max_pupil_error_mm"], 1.e-7)

    def test_repeatability_from_a_fresh_request(self):
        self.assertEqual(json.dumps(self.nominal, allow_nan=False), json.dumps(run(), allow_nan=False))
        second = run(MODE.seed+1)
        v1, _, _ = arrays(self.nominal["prescription"])
        v2, _, _ = arrays(second["prescription"])
        self.assertGreater(float(np.linalg.norm(v1-v2)), .001)

    def test_fold_choices_are_real_optical_controls(self):
        m = self.nominal["metrics"]
        bare, coated = run(fold="tir_prism"), run(fold="coated_prism")
        for item in (bare, coated):
            self.assertEqual(item["hard_failures"], [])
            self.assertAlmostEqual(item["metrics"]["rms_um"], m["rms_um"], places=6)
            self.assertEqual(gate_failures(MODE.gates, item["metrics"], LIMITS), [])
        self.assertGreater(min(bare["evidence"]["dense"]["tir_margin_FdC_deg"]), .25)
        self.assertGreater(bare["metrics"]["throughput"], m["throughput"])
        self.assertLess(coated["metrics"]["throughput"], m["throughput"])
        straight = run(fold="straight")
        self.assertEqual(straight["hard_failures"], [])
        self.assertAlmostEqual(straight["metrics"]["rms_um"], m["rms_um"], places=6)
        self.assertGreater(straight["metrics"]["depth_mm"], 3*m["depth_mm"])
        self.assertEqual(gate_failures(MODE.gates, straight["metrics"], LIMITS), ["depth_mm"])
        self.assertEqual(gate_failures(MODE.gates, straight["metrics"], {**LIMITS, "depth_mm": 40.}), [])

    def test_negative_controls_stay_failed(self):
        short = run(fold_scale=.74)
        self.assertLess(short["metrics"]["min_clear_mm"], 0.)
        self.assertGreater(short["evidence"]["dense"]["vignetted_rays"], 0)
        self.assertLess(short["metrics"]["sensor_capture"], .90)
        self.assertTrue(any("Clipped" in reason for reason in short["hard_failures"]))
        # Same completely known post-stop geometry. Substitute a lower-index bare prism.
        lens = Objective(PARAMS, standard().rows, np.random.default_rng(MODE.seed))
        lens.prism = min(standard().rows, key=lambda g: g["nd"])
        v, _, _ = arrays(self.nominal["prescription"])
        bare = assembly(lens, v, {**PARAMS, "fold": "tir_prism"})
        result, _, _ = measure(lens, v, bare, False, lambda: False)
        self.assertLess(min(result["tir_margin_FdC_deg"]), 0.)
        self.assertTrue(any("total-reflection" in s for s in result["hard_failures"]))

    def test_variable_physical_targets(self):
        alt = run(efl_mm=21., f_number=4.6, sensor_width_mm=6., sensor_height_mm=4.5,
                  fold_to_sensor_mm=26., pieces=7)
        rx = alt["prescription"]
        self.assertEqual(len(rx["glass_order"]), 7)
        self.assertAlmostEqual(2.*rx["stop_radius_mm"], 21./4.6)
        self.assertEqual(rx["sensor_wh_mm"], [6., 4.5])
        self.assertAlmostEqual(rx["sequence"][-1]["world_vertex_mm"][0], 26.)
        v, n, _ = arrays(rx)
        self.assertAlmostEqual(rx["stop_path_mm"]+v[len(n):].sum(), 26., places=10)
        self.assertAlmostEqual(alt["metrics"]["efl_mm"]/alt["metrics"]["f_number"], 21./4.6)
        self.assertGreater(abs(alt["metrics"]["efl_mm"]-self.nominal["metrics"]["efl_mm"]), .2)
        self.assertEqual(sum(s["limit"] for s in alt["evidence"]["optimization"]["stages"]), PARAMS["steps"])

    def test_external_glasses_are_used_for_lenses_and_front(self):
        rows = []
        for i, g in enumerate(standard().rows):
            idx = [1.+.991*(x-1.) for x in g["n"]]
            rows.append(dict(name=f"External {i}", n=idx, nd=idx[1], vd=g["vd"]))
        snapshot = json.dumps(rows)
        data = run(catalog=rows)
        self.assertEqual(json.dumps(rows), snapshot)
        reference = {r["name"]: r["n"] for r in rows}
        for s in data["prescription"]["sequence"]:
            if s["medium_after"] != "air":
                self.assertEqual(s["n_after_FdC"], reference[s["medium_after"]])
        self.assertNotEqual(data["metrics"]["rms_um"], self.nominal["metrics"]["rms_um"])

    def test_dense_corner_on_the_exported_world_geometry(self):
        # A third integration with 10 annuli and an independent azimuthal phase.
        rx = json.loads(json.dumps(self.nominal["prescription"]))
        target = .5*np.array(rx["sensor_wh_mm"])
        optical = aim(rx, target[None]/PARAMS["efl_mm"])
        t, weights = np.polynomial.legendre.leggauss(10)
        phi = 2.*np.pi*(np.arange(32)+.687)/32
        disk = np.sqrt((1.+t[:, None, None])*.5)*np.c_[np.cos(phi), np.sin(phi)][None]
        pupil = rx["stop_radius_mm"]*disk.reshape(-1, 2)
        a = optical["affine"][0]
        start = (a[:, None, 0]+pupil[None]@a[:, 1:]).reshape(-1, 3)
        ray = np.repeat(optical["incident"], len(pupil), axis=0)
        path, cut = _world(rx, start, ray, np.repeat(np.arange(3), len(pupil)))
        self.assertTrue((cut >= len(rx["sequence"])-1).all())
        spot = path[:, -1]@np.array(rx["sensor_uv_xyz"]).T
        mass = np.tile(np.repeat(weights/64., 32), 3)/3.
        center = mass@spot
        rms = 1000.*np.sqrt(mass@((spot-center)**2).sum(1))
        recorded = next(r for r in self.nominal["fields"] if r["label"] == "Nominal corner")
        self.assertLess(abs(recorded["rms_um"]-rms), .03)
        self.assertGreaterEqual(mass@(abs(spot) <= target).all(1), .90)

    def test_native_jacobian_against_central_differences(self):
        v, n, radius = arrays(self.nominal["prescription"])
        rays = np.array([[.2, .3, .09, -.07, 0.], [-.97, .36, .13, .04, 1.], [.5, -1., 0., .02, 2.]])
        _, jacobian, _, failed = trace(v, n, radius, rays, differential=True)
        self.assertFalse(failed)
        step = 1.e-6
        for axis in [0, 5, 11, len(n), len(n)+4, len(v)-1]:
            d = np.eye(len(v))[axis]*step
            plus = trace(v+d, n, radius, rays)[0][:, :2]
            minus = trace(v-d, n, radius, rays)[0][:, :2]
            np.testing.assert_allclose(jacobian[:, :, axis], (plus-minus)/(2.*step),
                                       rtol=1.e-6, atol=1.e-7)

    def test_impossible_input_and_cooperative_cancel(self):
        for params in ({"pieces": 6.5}, {"fold": "unknown"}, {"f_number": float("nan")},
                       {"efl_mm": 50., "f_number": 2., "fold_to_sensor_mm": 12.}):
            with self.assertRaises(NoDesign):
                solve(MODE.key, params, MODE.seed, standard().rows)
        with self.assertRaises(NoDesign):
            solve(MODE.key, PARAMS, MODE.seed, standard().rows[:1])
        ticks = iter(range(10))
        with self.assertRaises(Cancelled):
            solve(MODE.key, PARAMS, MODE.seed, standard().rows, lambda: next(ticks) > 4)


if __name__ == "__main__":
    unittest.main()
