# SPDX-License-Identifier: MIT
# ruff: noqa: E402
# Resolve the two source directories before importing the local modules.
"""Real, single-seed tests for the finite projection designer."""

from __future__ import annotations

from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

HOME = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HOME / "engine"), str(HOME / "app")]

import anamorphic
import anamorphic_measure as audit
import anamorphic_optics as optics
import anamorphic_verify as replay
from catalogs import standard
from design_api import Cancelled, NoDesign, gate_failures


MODE = anamorphic.MODES[0]
DEFAULTS = {p.key: p.default for p in MODE.params}
LIMITS = {g.key: g.default for g in MODE.gates if g.enabled}


def solve(seed=MODE.seed, **overrides):
    params = MODE.parameters({**DEFAULTS, **overrides})
    return anamorphic.solve(MODE.key, params, seed, standard().rows)


class Projection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = solve()

    def test_default_and_widgets(self):
        r = self.result
        self.assertEqual(r["hard_failures"], [])
        self.assertEqual(gate_failures(MODE.gates, r["metrics"], LIMITS), [])
        self.assertEqual(len(r["views"]), 2)
        for view in r["views"]:
            self.assertEqual(sum(s["role"] == "glass" for s in view["shapes"]), 8)
            self.assertEqual(sum(s["role"] == "stop" for s in view["shapes"]), 2)
            self.assertEqual({ray["field"] for ray in view["rays"]}, {0, 1, 2})
            for ray in view["rays"]:
                self.assertEqual(len(ray["points"]), 19)
                self.assertTrue(np.all(np.diff(np.array(ray["points"])[:, 0]) > 0))
        self.assertEqual(len(r["table"]), 19)
        self.assertGreaterEqual(len(r["fields"]), 4)
        for field in r["fields"]:
            self.assertEqual(len(field["spots_um"]), 3)
            self.assertTrue(0 < len(field["spots_um"][0]) <= 128)
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)
        details = r["evidence"]
        self.assertEqual(details["primary"]["rays"], 81 * 3 * (144 + 1 + 32))
        self.assertEqual(details["repeat"]["rays"], 25 * 3 * (80 + 1 + 24))
        self.assertEqual(details["primary"]["clipped_rays"], 0)
        self.assertLess(details["max_repeat_rms_delta_um"], 0.01)
        self.assertLess(details["common_ray_max_error_mm"], 1.0e-7)
        self.assertLess(details["reverse"]["max_position_mm"], 1.0e-7)
        self.assertLess(details["reverse"]["max_slope"], 1.0e-8)
        self.assertAlmostEqual(max(details["field_grid"]["rms_um"]), r["metrics"]["rms_um"])
        np.testing.assert_allclose(
            np.array(details["d_line_matrices_xy"])[:, 0, :], [[-2.0, 0.0], [-1.5, 0.0]], atol=1.0e-8
        )

    def test_gates_do_not_erase_or_refit_the_endpoint(self):
        r = self.result
        metrics = r["metrics"]
        full = json.dumps(r, allow_nan=False)
        # A tighter gate should be enforced even if the two numbers
        # would be identical at display precision.
        strict = np.nextafter(metrics["rms_um"], 0.0)
        self.assertEqual(gate_failures(MODE.gates, metrics, {"rms_um": strict}), ["rms_um"])
        self.assertEqual(gate_failures(MODE.gates, metrics, {"rms_um": metrics["rms_um"]}), [])
        self.assertEqual(
            gate_failures(MODE.gates, metrics, {"geometric_modulation": 1.0}),
            ["geometric_modulation"],
        )
        self.assertEqual(json.dumps(r, allow_nan=False), full)
        large = solve(
            object_width_mm=20.0,
            object_height_mm=12.0,
            magnitude_x=2.4,
            magnitude_y=1.2,
            object_na=0.052,
        )
        self.assertEqual(large["hard_failures"], [])
        self.assertIn("rms_um", gate_failures(MODE.gates, large["metrics"], LIMITS))
        self.assertIn("sequence", large["prescription"])

    def test_seed_repeatability_and_crossed_layout(self):
        ref = self.result["prescription"]
        again = solve()
        self.assertEqual(ref, again["prescription"])
        other = solve(seed=MODE.seed + 1)
        self.assertNotEqual(ref["glass_names"], other["prescription"]["glass_names"])
        self.assertEqual(other["hard_failures"], [])
        crossed = solve(layout="crossed", object_width_mm=14.0, object_height_mm=8.0)
        self.assertEqual(crossed["hard_failures"], [])
        self.assertEqual(gate_failures(MODE.gates, crossed["metrics"], LIMITS), [])
        rx = crossed["prescription"]
        self.assertEqual(rx["group_power_axes"], list("XYXY"))
        self.assertEqual(rx["object_size_mm"], [14.0, 8.0])
        self.assertEqual(rx["screen_size_mm"], [29.0, 13.0])
        self.assertEqual(
            {r["cylinder_axis"] for r in rx["sequence"] if r["kind"] == "cylinder"}, {"X", "Y"}
        )

    def test_custom_catalog_and_nondefault_scale(self):
        rows = [
            dict(name="Custom A", nd=1.55, vd=61.1111111, n=[1.556, 1.55, 1.547]),
            dict(name="Custom B", nd=1.72, vd=30.0, n=[1.736, 1.72, 1.712]),
        ]
        params = dict(DEFAULTS, magnitude_x=1.8, magnitude_y=1.4, object_na=0.039)
        r = anamorphic.solve(MODE.key, params, 43122, rows)
        self.assertEqual(r["hard_failures"], [])
        rx = r["prescription"]
        self.assertEqual(rx["target_magnification"], [-1.8, -1.4])
        self.assertAlmostEqual(r["metrics"]["object_na_measured"], 0.039, delta=0.0015)
        np.testing.assert_allclose(
            [r["metrics"]["corner_mx"], r["metrics"]["corner_my"]], [-1.8, -1.4], rtol=0.0025
        )
        self.assertEqual(rx["glass_names"], ["Custom A", "Custom B"] * 4)
        for i, element in enumerate(rx["elements"]):
            self.assertEqual(element["n"], rows[i % 2]["n"])

    def test_json_replay_and_shared_centroid(self):
        # Rebuild an off-axis corner spot from the prescription alone.
        # Form the second moment explicitly across all three colors.
        rx = json.loads(json.dumps(self.result["prescription"]))
        half = np.array(rx["object_size_mm"]) / 2
        nodes, weights = np.polynomial.legendre.leggauss(6)
        angle = np.arange(24) * np.pi / 12.0 + 0.798
        p = []
        for j, t in enumerate(nodes):
            a = angle + 2.0 * np.pi * j * 0.293
            p.append(np.sqrt((t + 1.0) / 2) * np.column_stack((np.cos(a), np.sin(a))))
        pupil = np.tile(np.vstack(p), (3, 1))
        color = np.repeat(np.arange(3), 144)
        xy = np.tile(half, (len(color), 1))
        raw, clearance, _ = replay.launch(rx, xy, pupil, color)
        self.assertGreater(clearance, 0.2)
        weight = np.tile(np.repeat(weights / 144.0, 24), 3)
        self.assertAlmostEqual(weight.sum(), 1.0)
        centroid = weight @ raw[:, :2]
        radius2 = np.sum((raw[:, :2] - centroid) ** 2, axis=1)
        rms_um = np.sqrt(weight @ radius2) * 1000.0
        self.assertAlmostEqual(rms_um, self.result["metrics"]["corner_rms_um"], delta=1.0e-6)
        # Deliberately block one face. A zero threshold list cannot
        # turn a clipped path into a physically admissible endpoint.
        rx["sequence"][0]["clear_radius_mm"] = 0.05
        _, margin, _ = replay.launch(rx, xy, pupil, color)
        self.assertLess(margin, 0.0)

    def test_aperture_hard_failure(self):
        # Test the same exact lens with a physically reduced front pair.
        layout = optics.Layout(DEFAULTS, MODE.seed, standard().rows)
        rx = self.result["prescription"]
        params = np.array(
            [row["curvature_x_per_mm"] or row["curvature_y_per_mm"] for row in rx["sequence"]]
            + [rx["object_distance_mm"]]
            + [row["thickness_to_next_mm"] for row in rx["sequence"]]
            + [rx["stop_radius_mm"]]
        )
        layout.radii[:4] = 3.0
        r = audit.evaluate(layout, params, [], lambda: False)
        self.assertTrue(any("Clipped" in label for label in r["hard_failures"]))
        self.assertGreater(r["evidence"]["primary"]["clipped_rays"], 0)
        self.assertEqual(gate_failures(MODE.gates, r["metrics"], {}), [])

    def test_exact_aim_derivative(self):
        layout = optics.Layout(DEFAULTS, MODE.seed, standard().rows)
        v = layout.vector(layout.init())
        obj = np.array([[8.0, 4.5], [-3.0, 4.0], [0.5, 3.3]])
        pupil = np.array([[0.5, 0.47], [0.1, -0.76], [-0.81, 0.45]])
        packet = (obj, pupil, np.arange(3))
        _, jac, _, bad = optics.run(layout, v, *packet, gradient=True)
        self.assertEqual(bad, 0)
        for i in (0, 7, 11, 18, 23, 26, 34, 35):
            h = 2.0e-8 if i < 17 else 2.0e-5
            delta = np.eye(len(v))[i] * h
            plus, minus = [optics.run(layout, p, *packet)[0][:, :2] for p in (v + delta, v - delta)]
            np.testing.assert_allclose(
                jac[:, :, i], (plus - minus) / (2.0 * h), rtol=2.0e-6, atol=1.0e-6
            )

    def test_invalid_settings_and_cancellation(self):
        rows = standard().rows
        for change in (
            dict(layout="unknown"),
            dict(object_na=0.1),
            dict(magnitude_x=float("nan")),
            dict(object_width_mm=True),
            dict(displaced_sensor=0.0),
        ):
            with self.assertRaises(NoDesign):
                anamorphic.solve(MODE.key, {**DEFAULTS, **change}, MODE.seed, rows)
        for invalid in ([], rows[:1], [rows[0], rows[0]], [rows[1], {"name": "No dispersion"}]):
            with self.assertRaises(NoDesign):
                anamorphic.solve(MODE.key, DEFAULTS, MODE.seed, invalid)
        with patch.object(optics, "kernel", side_effect=AssertionError("Unexpected trace")):
            with self.assertRaises(Cancelled):
                anamorphic.solve(MODE.key, DEFAULTS, MODE.seed, rows, cancelled=lambda: True)
        ticks = iter([False] * 5 + [True])
        with self.assertRaises(Cancelled):
            anamorphic.solve(MODE.key, DEFAULTS, MODE.seed, rows, cancelled=lambda: next(ticks))


if __name__ == "__main__":
    unittest.main()
