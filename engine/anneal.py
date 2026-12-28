"""Batched annealing for the free surface curvatures of a spherical lens.

One controller drives both solvers. They supply the optical objective and the
same row layout. The schedule and move sizes are specific to normalized lens
coordinates. See docs/search.md for the derivation and paper references.
"""
from __future__ import annotations

import numpy as np

ROUNDS = 5
METHOD = "barker-1"


def _loss(evaluate, rows):
    loss = np.asarray(evaluate(rows), dtype=np.float64)
    if loss.shape != (len(rows),):
        raise ValueError("Expected one optical loss per prescription.")
    return np.where((loss >= 0) & np.isfinite(loss), loss, np.inf)


def _accept(current, candidate, temperature, noise):
    """Barker decision in log energy, with an explicit infeasible state."""
    # P(move) = 1/(1+exp(delta/T)). Comparing to logistic noise keeps even
    # extreme ratios finite and avoids division by the incumbent loss.
    possible = np.isfinite(candidate)
    both = possible & np.isfinite(current)
    move = possible & ~both
    move[both] = candidate[both] - current[both] < temperature * noise[both]
    return move


def _shortlist(loss, glass, limit):
    """Prefer different ordered glass assignments, then fill by optical loss."""
    seen, selected, repeats = set(), [], []
    for index in np.argsort(loss, kind="stable"):
        if not np.isfinite(loss[index]):
            break
        key = tuple(glass[index])
        if key in seen:
            repeats.append(index)
        else:
            seen.add(key)
            selected.append(index)
            if len(selected) == limit:
                break
    return np.asarray((selected+repeats)[:limit], dtype=np.intp)


def refine(initial, glass, mask, seed, limit, evaluate, history=None):
    """Return original row IDs and shortlisted seeds for damped least squares.

    A row contains vertex positions and indices, then d-1 free curvatures and
    a focus parameter. Material, thickness and focus stay fixed in this stage.
    The solver computes the final curvature from the focal-length constraint.
    """
    n, d = len(initial), len(mask)
    if (d < 3 or initial.shape != (n, 5*d) or glass.shape != (n, mask.count("G"))
            or not 1 <= limit <= n):
        raise ValueError("Invalid search population or shortlist.")
    moves, decisions = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    free = slice(4*d, -1)
    # Moving both bounding curvatures of one element together changes its bend
    # while leaving their difference unchanged. Avoid the solved final face.
    pairs = np.array([j for j in range(d-2) if mask[j] == "G"], dtype=np.intp)
    active = initial.copy()
    champion = initial.copy()
    # The log transform makes relative spot changes comparable across lenses.
    # The floor only regularizes a perfect zero.
    def energy(rows):
        return np.log(np.maximum(_loss(evaluate, rows), np.finfo(float).tiny))

    state = energy(active)
    minimum = state.copy()
    def snapshot(step, moved):
        if history is not None:
            finite = np.isfinite(minimum)
            best = float(minimum[finite].min()) if finite.any() else None
            history.append(dict(round=step, feasible=int(finite.sum()), moves=int(moved),
                                best_log_loss=best))
    snapshot(0, 0)
    for step, heat in enumerate(np.geomspace(0.32, 0.018, ROUNDS)):
        proposal = active.copy()
        width = 0.22 * np.sqrt(heat)
        if step % 2 and len(pairs):
            front = 4*d + moves.choice(pairs, n)
            offsets = moves.normal(0., 1.6*width, size=(n, 1))
            proposal[np.arange(n)[:, None], np.column_stack((front, front+1))] += offsets
        else:
            proposal[:, free] += moves.normal(0., width, size=(n, d-1))

        candidate = energy(proposal)
        # The archive is independent of the Markov chains. A useful trial
        # remains available for local refinement even if the chain rejects it.
        advance = _accept(state, candidate, heat, decisions.logistic(size=n))
        record = candidate < minimum
        np.copyto(champion[:, free], proposal[:, free], where=record[:, None])
        np.minimum(minimum, candidate, out=minimum)
        np.copyto(active[:, free], proposal[:, free], where=advance[:, None])
        np.copyto(state, candidate, where=advance)
        snapshot(step+1, advance.sum())

    slots = _shortlist(minimum, glass, limit)
    return slots, champion[slots]
