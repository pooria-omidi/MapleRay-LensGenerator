"""Reduced-angle optics on visible intervals only. All lengths in mm."""
import math
from dataclasses import dataclass

import torch

from .paraxial import matrix


WAVES = (486.1327, 587.5618, 656.2725)
AIR = (1., 1., 1.)


@dataclass(frozen=True)
class Chain:
    c: tuple
    # After each interface, including terminal air. Spectral order F,d,C.
    media: tuple
    # Gap redaction is a cut, never zero thickness.
    lengths: tuple

    def power(self, i, w=1):
        left = self.media[i-1][w] if i else 1.
        right = self.media[i][w]
        if left is not None and right is not None:
            return (right-left)*self.c[i]

    def path(self, i, j, w=None):
        if j < i:
            value = self.path(j, i, w)
            return None if value is None else -value
        terms = []
        for k in range(i, j):
            n = 1. if w is None else self.media[k][w]
            if n is None or self.lengths[k] is None:
                return None
            terms.append(n*self.lengths[k])
        return math.fsum(terms)

    def abcd(self, first, last, w=1):
        # This API represents complete air-bounded components only.
        if (first and self.media[first-1] != AIR) or self.media[last] != AIR:
            return None
        t = (0.,) + self.lengths[first:last]
        n = tuple(v[w] for v in self.media[first:last+1])
        if None in t or None in n:
            return None
        c, t, n = (torch.tensor([v], dtype=torch.float64) for v in
                   (self.c[first:last+1], t, n))
        m, ok = matrix(c, t, n, torch.ones_like(t, dtype=torch.bool))
        if ok.item() and torch.isfinite(m).all():
            return tuple(m.flatten().tolist())

    def cardinal(self, w=1):
        m = self.abcd(0, len(self.c)-1, w)
        if m is None or abs(m[2]) < 1e-12:
            return None
        return -1/m[2], -m[0]/m[2]


def dispersion(indices):
    """Slots 1-4: reference index, delta, relative delta, residual to F/C fit."""
    f, d, c = indices
    x = [1/w**2 for w in WAVES]
    for i, n in enumerate(indices):
        delta = ratio = residual = None
        if n is not None and d is not None:
            delta = n-d
            if f is not None and c is not None:
                if abs(f-c) > 1e-12:
                    ratio = delta/(f-c)
                residual = n - (c+(f-c)*(x[i]-x[2])/(x[0]-x[2]))
        yield (None if n is None else n-1, delta, ratio, residual, None, None)
