"""Deterministic checks for the annealer and the compiled MapleRay kernel."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

HOME = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HOME/"engine"), str(HOME/"app")]
import anneal
from optics import measure, trace_paths, tracer, WAVES


class Annealing(unittest.TestCase):
    def setUp(self):
        self.mask = "GAGA"
        self.initial = np.arange(80, dtype=float).reshape(4, 20) / 80
        self.glass = np.array([[1, 2], [1, 2], [2, 1], [2, 2]])

    def search(self, seed, cost, limit=4):
        return anneal.refine(self.initial, self.glass, self.mask, seed, limit, cost)

    def test_barker_threshold_and_infeasibility(self):
        # Delta / T = 2. A move is taken exactly when logistic noise exceeds 2.
        current = np.array([0., 0., 1., 1., np.inf, 0., np.inf])
        trial = np.array([1., 1., 1., 1., 0., np.inf, np.inf])
        noise = np.array([1.99, 2.01, -.1, .1, -99., 99., 99.])
        with np.errstate(all="raise"):
            take = anneal._accept(current, trial, .5, noise)
        np.testing.assert_array_equal(take, [False, True, False, True, True, False, False])

    def test_repeatable_seed_and_fixed_inputs(self):
        original, glasses = self.initial.copy(), self.glass.copy()
        def run(seed):
            calls = []
            def cost(rows):
                calls.append(rows.copy())
                return np.sum(rows[:, 16:19]**2, axis=1)
            self.search(seed, cost)
            return np.stack(calls)
        a = run(771)
        np.testing.assert_array_equal(a, run(771))
        self.assertFalse(np.array_equal(a[1], run(772)[1]))
        self.assertEqual(len(a), 1 + anneal.ROUNDS)
        for trial in a:
            np.testing.assert_array_equal(trial[:, :16], original[:, :16])
            np.testing.assert_array_equal(trial[:, -1], original[:, -1])
        np.testing.assert_array_equal(self.initial, original)
        np.testing.assert_array_equal(self.glass, glasses)

    def test_archive_even_when_the_chain_rejects(self):
        # The second proposal bends the first element. Its paired move should
        # survive in the archive even when every chain stays at the origin.
        calls = []
        def cost(rows):
            calls.append(rows.copy())
            return np.full(len(rows), 0. if len(calls) == 3 else 1.)
        with patch.object(anneal, "_accept", return_value=np.zeros(4, dtype=bool)):
            slots, best = self.search(61, cost)
        np.testing.assert_array_equal(best, calls[2][slots])
        change = calls[2] - self.initial
        np.testing.assert_allclose(change[:, 16], change[:, 17], atol=1.e-15)
        self.assertTrue(np.all(change[:, 16] != 0.))
        np.testing.assert_array_equal(change[:, 18:], 0.)

    def test_diversity_and_fallback(self):
        loss = np.array([1., 2., 3., 4.])
        np.testing.assert_array_equal(anneal._shortlist(loss, self.glass, 4), [0, 2, 3, 1])
        np.testing.assert_array_equal(anneal._shortlist(loss, self.glass, 2), [0, 2])
        slots, _ = self.search(4, lambda _: [np.nan, -1., np.inf, 0.])
        np.testing.assert_array_equal(slots, [3])
        slots, rows = self.search(4, lambda _: [np.inf]*4)
        self.assertEqual(len(slots), 0)
        self.assertEqual(rows.shape, (0, 20))
        with self.assertRaises(ValueError):
            self.search(4, lambda _: np.zeros((4, 1)))


class SphericalTracer(unittest.TestCase):
    # Plane-parallel plates give an independent analytic answer for oblique
    # rays, including dispersion and the launch point before an internal stop.
    n1 = (1.53, 1.52, 1.51)
    n2 = (1.65, 1.63, 1.62)
    air = (1., 1., 1.)

    def plates(self, internal=False):
        z = [0, 1, 3, 4, 6, 10] if internal else [0, 2, 3, 5, 7, 12]
        media = [self.n1, self.air, self.air] if internal else [self.air, self.n1, self.air]
        media += [self.n2, self.air, self.air]
        table = np.array([[v, 0, 6, 0, *n] for v, n in zip(z, media)], dtype=float)
        table[2 if internal else 0, 2] = 1.
        return table

    def run_rays(self, table, stop, nodes, expected=0):
        rays = np.ascontiguousarray(nodes, dtype=float)
        paths = np.full((len(rays), len(table)+1, 3), np.nan)
        fault = np.zeros(3, dtype=np.int32)
        status = tracer()(len(table), stop, table, -2., len(rays), rays, paths, fault)
        self.assertEqual(status, expected, fault)
        return fault if expected else paths

    def test_oblique_rays_and_stop_aiming(self):
        slope = .25
        angle = math.atan(slope)
        def transmitted(n):
            return math.tan(math.asin(math.sin(angle)/n))
        for internal in (False, True):
            with self.subTest(internal=internal):
                table = self.plates(internal)
                x, y = .3, -.2
                nodes = [[k, slope, x, y] for k in range(3)]
                paths = self.run_rays(table, 2 if internal else 0, nodes)
                for k, ray in enumerate(paths):
                    a = transmitted(self.n1[k])
                    b = transmitted(self.n2[k])
                    if internal:
                        first = y - 2*slope - a
                        steps = [2*slope, a, 2*slope, slope, 2*b, 4*slope]
                    else:
                        first = y
                        steps = [2*slope, 2*slope, a, 2*slope, 2*b, 5*slope]
                    ys = first - 2*slope + np.cumsum([0., *steps])
                    np.testing.assert_allclose(ray[:, 0], x, atol=1.e-12, rtol=0)
                    np.testing.assert_allclose(ray[:, 1], ys, atol=1.e-12, rtol=0)
                    np.testing.assert_allclose(ray[:, 2], [-2., *table[:, 0]], atol=1.e-12, rtol=0)

    def test_both_spherical_vertex_branches(self):
        for curvature in (.1, -.1, 1.e-12, -1.e-12):
            with self.subTest(curvature=curvature):
                table = self.plates()
                table[1, 1] = curvature
                ray = self.run_rays(table, 0, [[1, 0., 0., 1.]])[0]
                sag = curvature / (1. + math.sqrt(1. - curvature**2))
                theta = math.asin(curvature / self.n1[1]) - math.asin(curvature)
                self.assertAlmostEqual(ray[2, 2], 2.+sag, places=12)
                self.assertAlmostEqual(ray[3, 1], 1.+(1.-sag)*math.tan(theta), places=12)

    def test_clipping_and_invalid_inputs(self):
        table = self.plates()
        nodes = [[0, 0., 0., 1.], [0, 0., 0., 1.001]]
        fault = self.run_rays(table, 0, nodes, expected=3)
        np.testing.assert_array_equal(fault, [1, 0, 2])
        for col, value in ((1, .5), (2, -1.), (3, 1.e-8), (4, np.nan)):
            changed = table.copy()
            changed[1, col] = value
            self.run_rays(changed, 0, nodes[:1], expected=1)
        self.run_rays(table, 0, [[3, 0., 0., 0.]], expected=1)

    def test_unsupported_prescriptions(self):
        with self.assertRaisesRegex(ValueError, "spherical"):
            measure({"final": {"surfaces": [{"a4": 1.e-10}]}})
        with self.assertRaisesRegex(ValueError, "infinity"):
            trace_paths(dict(final={}, waves_nm=WAVES, spec=dict(ambient=1, conjugate="finite")), [])


if __name__ == "__main__":
    unittest.main()
