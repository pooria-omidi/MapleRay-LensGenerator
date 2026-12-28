# SPDX-License-Identifier: MIT
# ruff: noqa: E402
"""Run against a locally built CPU library and the bundled synthetic glass."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

HOME = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HOME / "engine"), str(HOME / "app")]

import vision
from catalogs import standard
from design_api import Cancelled, NoDesign, gate_failures


MACRO, OBJECT, DOUBLE = vision.MODES


def parameters(mode):
    return {p.key: p.default for p in mode.params}


def limits(mode):
    return {g.key: g.default for g in mode.gates if g.enabled}


def solve(mode, seed=None, rows=None, **kwargs):
    return vision.solve(mode.key, {**parameters(mode), **kwargs},
                        mode.seed if seed is None else seed, standard().rows if rows is None else rows)


class Vision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {mode.key: solve(mode) for mode in vision.MODES}

    def test_all_default_modes_pass_and_serialize(self):
        for mode in vision.MODES:
            with self.subTest(mode=mode.key):
                row = self.rows[mode.key]
                self.assertEqual(json.loads(json.dumps(row, allow_nan=False)), row)
                self.assertFalse(row["hard_failures"])
                self.assertFalse(gate_failures(mode.gates, row["metrics"], limits(mode)))
                rx = row["prescription"]
                self.assertEqual(rx["kind"], mode.key)
                self.assertEqual(rx["targets"], parameters(mode))
                self.assertEqual(rx["groups"], [2, 1, 1, 1, 1, 2])
                self.assertEqual(len(rx["glass"]), 8)
                self.assertEqual(len(rx["surfaces"]), 14)
                self.assertEqual(len(row["table"]), 17)
                self.assertEqual(row["table"][8]["name"], "Stop")
                self.assertEqual(row["table"][-1]["name"], "Image")
                view, = row["views"]
                self.assertEqual(sum(s["role"] == "glass" for s in view["shapes"]), 8)
                self.assertEqual(sum(s["role"] == "stop" for s in view["shapes"]), 2)
                self.assertEqual({r["field"] for r in view["rays"]}, {0, 1, 2})
                for ray in view["rays"]:
                    points = np.asarray(ray["points"])
                    self.assertEqual(points.shape, (16, 2))
                    self.assertTrue(np.all(np.diff(points[:, 0]) > 0.))

    def test_full_beam_and_independent_checks(self):
        for mode in vision.MODES:
            with self.subTest(mode=mode.key):
                row = self.rows[mode.key]
                ev = row["evidence"]
                self.assertEqual(ev["rays_traced"], 3*3*(13*105+21*153))
                self.assertEqual(ev["detector_checks"], ev["rays_traced"]*(3 if mode is DOUBLE else 1))
                self.assertEqual(ev["clipped_rays"], 0)
                self.assertEqual(ev["detector_misses"], 0)
                self.assertLess(ev["aim_error_mm"], 1.e-8)
                self.assertLess(ev["max_repeat_rms_delta_um"], .05)
                self.assertEqual(ev["reciprocity"]["rays"], 144)
                for k, value in ev["reciprocity"].items():
                    if k != "rays":
                        self.assertLess(value, 1.e-7, k)
                np.testing.assert_allclose(ev["paraxial_object_to_image_d"][0], [-.5, 0.], atol=1.e-10)
                self.assertEqual(len(ev["positions"]), 18 if mode is DOUBLE else 6)
                primary, moved = [], []
                for pos in ev["positions"]:
                    displaced = pos["object_distance_change_mm"] or pos["sensor_z_change_mm"]
                    (moved if displaced else primary).extend(pos["rms_um"])
                self.assertEqual(row["metrics"]["rms_um"], max(primary))
                self.assertEqual(row["metrics"]["shift_rms_um"], max(moved))
                for field in row["fields"]:
                    spots = np.asarray(field["spots_um"])
                    self.assertEqual(spots.shape, (3, 120, 2))
                    np.testing.assert_allclose(spots.mean((0, 1)), np.zeros(2), atol=1.e-9)
                    self.assertAlmostEqual(np.sqrt(np.sum(spots**2, axis=2).mean()), field["rms_um"])

    def test_actual_chief_rays_and_shift_response(self):
        macro, obj, both = (self.rows[m.key]["metrics"] for m in vision.MODES)
        self.assertGreater(macro["object_chief_deg"], 1.)
        self.assertGreater(macro["image_chief_deg"], 1.)
        self.assertGreater(obj["image_chief_deg"], 1.)
        self.assertEqual(obj["telecentric_deg"], obj["object_chief_deg"])
        self.assertEqual(both["telecentric_deg"], max(both["object_chief_deg"], both["image_chief_deg"]))
        self.assertGreater(macro["scale_drift_pct"], obj["scale_drift_pct"])
        rx = deepcopy(self.rows[DOUBLE.key]["prescription"])
        rx["targets"]["sensor_shift_mm"] = .5
        extended = vision.remeasure(rx)
        self.assertEqual(extended["metrics"]["rms_um"], both["rms_um"])
        self.assertGreater(extended["metrics"]["shift_rms_um"], both["shift_rms_um"])
        self.assertIn("shift_rms_um", gate_failures(DOUBLE.gates, extended["metrics"], limits(DOUBLE)))

    def test_replay_has_no_solver_or_live_catalog_dependency(self):
        original = self.rows[DOUBLE.key]
        rx = json.loads(json.dumps(original["prescription"]))
        with patch.object(vision.Fit, "run", side_effect=AssertionError("optimizer called")):
            measured = vision.remeasure(rx)
        self.assertNotIn("fit", measured["evidence"])
        for key in ("metrics", "table", "views", "fields", "hard_failures"):
            self.assertEqual(measured[key], original[key])
        # Change the aperture itself. A reader using saved labels would miss this.
        rx["stop"]["r"] *= .8
        changed = vision.remeasure(rx)
        self.assertGreater(changed["metrics"]["working_fno"], 9.)
        self.assertNotEqual(changed["metrics"]["rms_um"], original["metrics"]["rms_um"])

    def test_strict_threshold_keeps_the_endpoint(self):
        row = self.rows[MACRO.key]
        before = json.dumps(row, allow_nan=False)
        rms = row["metrics"]["rms_um"]
        self.assertEqual(gate_failures(MACRO.gates, row["metrics"], {"rms_um": rms}), [])
        self.assertEqual(gate_failures(MACRO.gates, row["metrics"],
                                       {"rms_um": np.nextafter(rms, 0.)}), ["rms_um"])
        self.assertEqual(json.dumps(row, allow_nan=False), before)
        candidate = solve(MACRO, layout="6 singlets", budget=30)
        self.assertEqual(candidate["hard_failures"], [])
        self.assertIn("rms_um", gate_failures(MACRO.gates, candidate["metrics"], limits(MACRO)))
        self.assertEqual(len(candidate["prescription"]["glass"]), 6)

    def test_clipping_is_physical_and_cannot_be_gated_away(self):
        rx = deepcopy(self.rows[DOUBLE.key]["prescription"])
        for s in rx["surfaces"][:rx["stop"]["after_surface"]]:
            s["r"] = 5.
        clipped = vision.remeasure(rx)
        self.assertTrue(clipped["hard_failures"])
        self.assertLess(clipped["metrics"]["clearance_mm"], 0.)
        self.assertGreater(clipped["evidence"]["clipped_rays"], 0)
        rx = deepcopy(self.rows[OBJECT.key]["prescription"])
        rx["sensor_radius_mm"] = 3.
        cropped = vision.remeasure(rx)
        self.assertTrue(cropped["hard_failures"])
        self.assertGreater(cropped["evidence"]["detector_misses"], 0)

    def test_repeatability_seed_and_targets(self):
        ref = self.rows[MACRO.key]
        self.assertEqual(solve(MACRO)["prescription"], ref["prescription"])
        other = solve(MACRO, seed=MACRO.seed+1)
        self.assertNotEqual(other["prescription"]["surfaces"], ref["prescription"]["surfaces"])
        adjusted = solve(MACRO, magnification=.75, working_fno=10.)
        self.assertAlmostEqual(adjusted["metrics"]["signed_magnification"], -.75)
        self.assertAlmostEqual(adjusted["metrics"]["working_fno"], 10., delta=.3)
        self.assertNotEqual(adjusted["metrics"]["rms_um"], ref["metrics"]["rms_um"])

    def test_custom_material_rows_are_the_actual_indices(self):
        source = standard().rows
        rows = [dict(name=f"Custom {k}", nd=source[k]["nd"], vd=source[k]["vd"], n=source[k]["n"])
                for k in (2, 5)]
        rx = solve(DOUBLE, rows=rows)["prescription"]
        self.assertEqual({g["name"] for g in rx["glass"]}, {"Custom 2", "Custom 5"})
        self.assertTrue(all(g in rows for g in rx["glass"]))
        rows[0]["n"] = [1., 1., 1.]
        self.assertTrue(all(g["n"][2] > 1. for g in rx["glass"]))

    def test_invalid_input_and_cooperative_stop(self):
        for bad in [dict(layout="unknown"), dict(magnification=-.5), dict(budget=21.5),
                    dict(working_fno=float("nan")), dict(object_radius_mm=True), dict(unknown=4)]:
            with self.assertRaises(NoDesign):
                solve(MACRO, **bad)
        for bad in [[], [{}], standard().rows[:1]]:
            with self.assertRaises(NoDesign):
                solve(DOUBLE, rows=bad)
        for seed in (-1, 1.5, True):
            with self.assertRaises(NoDesign):
                solve(MACRO, seed=seed)
        rx = deepcopy(self.rows[OBJECT.key]["prescription"])
        rx["stop"]["z"] = -1.
        with self.assertRaises(NoDesign):
            vision.remeasure(rx)
        with self.assertRaises(Cancelled):
            vision.remeasure(rx, cancelled=lambda: True)
        stop = iter((False, False, True))
        with self.assertRaises(Cancelled):
            vision.solve(DOUBLE.key, parameters(DOUBLE), 42, standard().rows, lambda: next(stop))


if __name__ == "__main__":
    unittest.main()
