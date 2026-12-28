# SPDX-License-Identifier: MIT
"""Bounded two-stage fit of the common F/d/C spot, scale and lateral color."""

import numpy as np
from scipy.optimize import least_squares
import anamorphic_optics as optics
from design_api import Cancelled, NoDesign

N = optics.N


def grids(half, stage):
    if stage == 0:
        fields = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.63, 0.64]]
        unit = np.vstack(([[0.0, 0.0]], 0.57 * optics.circle(4, 0.32), 0.96 * optics.circle(8)))
    else:
        fields = [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.48, 0.58],
            [0.66, 1.0],
            [1.0, 0.60],
            [0.65, 0.0],
            [0.0, 0.65],
        ]
        unit = np.vstack(
            (
                [[0.0, 0.0]],
                0.44 * optics.circle(6, 0.13),
                0.81 * optics.circle(8, 0.27),
                optics.circle(8),
            )
        )
    starts = np.asarray(fields) * half
    return starts, len(unit), optics.bundle(starts, unit)


def physical(layout, v):
    # Vectorized soft distances to the exact mechanical checks.
    cr = v[:, :N] * layout.radii
    sag = cr * layout.radii / (1.0 + np.sqrt(np.maximum(1.0 - cr**2, 0.01)))
    a, b = sag[:, :-1], sag[:, 1:]
    same = np.all(layout.mask[1:] == layout.mask[:-1], axis=1)
    g = v[:, N:-1]
    clearance = g[:, 1:-1] + np.where(
        same, np.minimum(b - a, 0.0), np.minimum(b, 0.0) - np.maximum(a, 0.0)
    )
    low = np.where(layout.n[:-1, 1] > 1.0, 1.25, 0.80)
    low[optics.S - 1 : optics.S + 1] = 2.5
    y = np.zeros((len(v), 2))
    u = np.ones_like(y)
    for i in range(optics.S):
        y = y + u * (g[:, i, None] / layout.before[i, 1])
        u = u - y * (layout.phi[i] * v[:, i, None])
    ratio = v[:, -1, None] / (y + u * g[:, optics.S, None])
    return np.maximum(
        0.0,
        np.column_stack(
            (
                65.0 * (low - clearance),
                350.0 * (abs(cr) - 0.78),
                8000.0 * (0.024 - ratio),
                8000.0 * (ratio - 0.074),
                25.0 * (58.0 - g[:, 0]),
                25.0 * (120.0 - g[:, -1]),
            )
        ),
    )


class Merit:
    def __init__(self, layout, stage, cancelled):
        self.cancelled = cancelled
        self.layout = layout
        self.stage = stage
        self.fields, self.nu, self.inputs = grids(layout.half, stage)
        self.nf = len(self.fields)
        self.q0 = layout.init()
        self.size = (
            2 * self.nf * (3 * self.nu + 2)
            + physical(layout, layout.build(self.q0)).size
            + len(self.q0)
        )
        self.steps = 0
        self.rejects = 0
        self.saved = None

    def sample(self, q, deriv):
        if self.cancelled():
            raise Cancelled()
        if self.saved is not None and np.array_equal(q, self.saved[0]):
            return self.saved[2 if deriv else 1]
        e = self.layout
        nq = len(q)
        with np.errstate(divide="ignore", invalid="ignore"):
            params = e.vector(q)
        fail = not np.all(np.isfinite(params))
        if not fail:
            raw, jac, _, fail = optics.run(e, params, *self.inputs, gradient=True)
        self.steps += 1
        if fail:
            costs = np.full(self.size, 1.0e5)
            grad = np.zeros((self.size, nq))
            self.rejects += 1
        else:
            dp = e.differential(q)
            allv = np.vstack((params, params + 1.0e-7 * dp.T))
            stock = physical(e, allv)
            dg = (stock[1:] - stock[0]).T * 1.0e7
            dt = self.fields * e.mag
            n = self.nu
            unit = 1000.0 / np.sqrt(3 * n)
            hit = raw[:, :2].reshape((self.nf, 3, n, 2))
            g = (jac.reshape((-1, len(params))) @ dp).reshape((self.nf, 3, n, 2, nq))
            mean = hit.mean((1, 2))
            dm = g.mean((1, 2))
            colour = hit[:, 0].mean(1) - hit[:, 2].mean(1)
            dc = g[:, 0].mean(1) - g[:, 2].mean(1)
            bias = mean - dt
            reg = 0.15 if self.stage == 1 else 0.28
            costs = np.concatenate(
                (
                    (unit * (hit - mean[:, None, None, :])).ravel(),
                    (410.0 * bias).ravel(),
                    (470.0 * colour).ravel(),
                    stock[0],
                    reg * (q - self.q0),
                )
            )
            grad = np.vstack(
                (
                    (unit * (g - dm[:, None, None, :])).reshape(-1, nq),
                    (410.0 * dm).reshape(-1, nq),
                    (470.0 * dc).reshape(-1, nq),
                    dg,
                    reg * np.eye(nq),
                )
            )
        if not np.isfinite(costs).all() or not np.isfinite(grad).all():
            raise ArithmeticError("Non-finite merit")
        self.saved = q.copy(), costs, grad
        return grad if deriv else costs

    def run(self, q, limit):
        initial = self.sample(q, False)
        if self.rejects:
            raise NoDesign("The initial lens train could not be ray-aimed.")
        result = least_squares(
            lambda t: self.sample(t, False),
            q,
            jac=lambda t: self.sample(t, True),
            bounds=(self.layout.low, self.layout.high),
            method="trf",
            max_nfev=limit,
            x_scale="jac",
            ftol=1.0e-8,
            xtol=1.0e-8,
            gtol=1.0e-8,
        )
        return result.x, dict(
            max_calls=limit,
            actual_calls=self.steps,
            rays_per_call=len(self.inputs[0]),
            status=int(result.status),
            reason=result.message,
            invalid_calls=self.rejects,
            initial_merit=float(initial @ initial),
            terminal_merit=float(result.fun @ result.fun),
        )


def fit(layout, cancelled, budgets=(58, 92)):
    q = layout.init()
    stages = []
    for i, limit in enumerate(budgets):
        if cancelled():
            raise Cancelled()
        q, details = Merit(layout, i, cancelled).run(q, limit)
        stages.append(details)
    return layout.vector(q), stages
