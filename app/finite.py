"""Finite-conjugate refinement with an exact d-line focal length and image scale."""
from __future__ import annotations

from copy import deepcopy
import numpy as np

from design_api import Cancelled
from optics import pupil, trace_paths
from rays import first, matrix


def refine(record, iterations, cancelled=lambda: False):
    """Refine a refocused seed on an independent 7 × 3 × 32 fit grid.

    In air the first and last surface powers are free to close the C and D
    entries of the reduced-angle matrix. Holding C fixes focal length, and
    holding C*s + D fixes the paraxial magnification at object distance s.
    """
    f = record["spec"]["efl"]
    distance = record["spec"]["object_distance_mm"]
    height = record["spec"]["object_height_mm"]
    lens = record["final"]
    _, _, target_c, target_d = matrix(lens)
    denominator = target_c*distance + target_d
    x = np.array([s["c"]*f for s in lens["surfaces"][1:-1]])
    grid = pupil(32, .912)
    nodes = np.vstack([np.column_stack((np.full(32, k), np.full(32, h), grid))
                       for h in np.linspace(0, height, 7) for k in range(3)])
    calls = 0

    def centered(values):
        groups = values.reshape(7, -1, 2)
        return groups - groups.mean(axis=1, keepdims=True)

    def objective(v):
        nonlocal calls
        if cancelled():
            raise Cancelled()
        calls += 1
        trial = dict(lens, surfaces=deepcopy(lens["surfaces"]))
        surfaces = trial["surfaces"]
        for face, u in zip(surfaces[1:-1], v):
            face["c"] = float(u/f)
        surfaces[0]["c"] = surfaces[-1]["c"] = 0.
        a, b, c, d = matrix(trial)
        if min(abs(b), abs(target_d)) < 1.e-7:
            return None
        rear = (d-target_d)/b
        front = (c-rear*a-target_c)/target_d
        surfaces[0]["c"] = front/(trial["glass"][0]["n"][1]-1.)
        surfaces[-1]["c"] = rear/(1.-trial["glass"][-1]["n"][1])
        if max(abs(s["c"]*f) for s in surfaces) >= 12:
            return None
        a, b, c, d = matrix(trial)
        if max(abs(c-target_c), abs(d-target_d)) > 1.e-9:
            return None
        gap = -(a*distance+b)/denominator
        trial["image"] = surfaces[-1]["z"]+gap
        try:
            paths, _ = trace_paths(dict(record, final=trial), nodes)
            para = first(trial, record["spec"])
        except ValueError:
            return None
        if para["bfl"] <= 0:
            return None
        direction = paths[:, -1]-paths[:, -2]
        slope = centered(direction[:, :2]/direction[:, 2:])
        blur = centered(paths[:, -1, :2])
        shift = -float((slope*blur).sum()/max(1.e-18, (slope*slope).sum()))
        trial["image"] += shift
        para.update(paraxial_magnification=1/denominator, paraxial_gap_mm=gap,
                    refocus_mm=shift, image_distance=gap+shift)
        residual = (blur+slope*shift)*1000.
        worst = np.sqrt((residual**2).sum(-1).mean(1)).max()
        return residual.ravel(), float(worst), trial, para

    state = objective(x)
    if state is None:
        return record
    damping = .002
    history = [state[1]]
    for _ in range(iterations):
        r = state[0]
        jac = np.zeros((len(r), len(x)))
        for j in range(len(x)):
            step = x.copy()
            step[j] += 1.e-5
            sample = objective(step)
            if sample is not None:
                jac[:, j] = (sample[0]-r)/1.e-5
        gram = jac.T@jac
        for _ in range(5):
            delta = np.linalg.solve(gram+damping*np.diag(gram.diagonal()+1), -jac.T@r)
            candidate = x + delta/max(1., abs(delta).max()/.18)
            sample = objective(candidate)
            if sample and sample[1] < state[1] and sample[0]@sample[0] < r@r:
                x, state, damping = candidate, sample, max(1.e-8, damping*.25)
                history.append(state[1])
                break
            damping *= 6
        else:
            break
    return dict(record, final=state[2], first=state[3], finite_refinement=dict(
        grid=[7, 3, 32], evaluations=calls, max_steps=iterations, fit_rms_um=history))
