"""Small, cancellable line-JSON worker. CPU generation never imports PyTorch."""
from __future__ import annotations

import ctypes as ct
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "app"))
from anneal import METHOD, ROUNDS, refine
from build_cpu import DLL
from population import Scheduler, propose as original_propose, lens_from, metrics
from rays import WAVES, first, geometry, matrix
from catalogs import MAX_ROWS, fingerprint, standard, validate


def propose(sch, glass, mask, seed):
    """Keep the original proposal for full catalogs. A narrow library need
    not contain both Vd>50 crowns and Vd<40 flints. Seed by the upper and
    lower Vd halves in that case, always using the selected optical data."""
    vd = np.array([g["vd"] for g in glass])
    if vd.min() < 40 and vd.max() > 50:
        return original_propose(sch, glass, mask, seed)
    rng = np.random.default_rng(seed)
    starts, m, d = sch.plan["starts"], mask.count("G"), len(mask)
    positive = rng.random((starts, m)) < .6
    positive[:, 0] = True
    positive[:, -1] = rng.random(starts) < .25
    center = np.median(vd)
    ids = np.where(positive, rng.choice(np.flatnonzero(vd >= center), positive.shape),
                   rng.choice(np.flatnonzero(vd <= center), positive.shape))
    n = np.array([g["n"] for g in glass])[ids]
    weight = rng.uniform(.3, 1.3, size=ids.shape)
    def share(selected):
        w = weight*selected
        return w / np.maximum(w.sum(1, keepdims=True), 1.e-12)
    neg = rng.uniform(.25, 1.45, size=(starts, 1)) * np.any(~positive, 1, keepdims=True)
    power = share(positive)*(1+neg) - share(~positive)*neg
    base = np.ones((starts, d, 4), dtype=np.float64)
    q, z = np.zeros((starts, d)), np.zeros(starts)
    j = 0
    for i, medium in enumerate(mask):
        base[:, i, 0] = z
        if medium == "G":
            base[:, i, 1:] = n[:, j]
            delta = power[:, j] / (n[:, j, 1]-1)
            q[:, i] = (rear if i and mask[i-1] == "G" else rng.uniform(-1.55, 1.55, starts)+delta/2)
            rear = q[:, i]-delta
            j += 1
        elif i < d-1:
            q[:, i] = rear
        if i < d-1:
            z += sch.intervals(rng, m, medium == "G", starts)
    return np.column_stack((base.reshape(starts, -1), q)), ids.astype(np.int16), power


def layout(req):
    n, groups = req["elements"], req["groups"]
    mode = req["stop"]
    if not (2 <= n <= 8 and 0 <= groups <= n and mode in ("auto", "front", "internal")):
        raise ValueError("Check the element count, groups and aperture stop.")
    if groups and (3*groups < n or (groups == 1 and mode == "internal")):
        raise ValueError("Choose more groups to fit the elements and stop.")
    rng = np.random.default_rng(req["seed"] + 120501)
    if not groups:
        minimum = max(2, (n+2)//3)
        groups = int(rng.integers(max(minimum, n-2), n+1))
    sizes = [s for s in product((1, 2, 3), repeat=groups) if sum(s) == n]
    mask = "".join("G"*k+"A" for k in sizes[rng.integers(len(sizes))])
    gaps = [j for j, s in enumerate(mask[:-1]) if s == "A"]
    if mode == "internal" or (mode == "auto" and gaps and rng.random() < .63):
        idx = int(rng.choice(gaps))
        site = dict(position="internal", after_surface=idx, after_piece=mask[:idx].count("G"),
                    fraction=float(rng.uniform(.26, .74)))
        stop = -(idx + site["fraction"])
    else:
        stop = float(rng.uniform(.055, .10))
        site = dict(position="front", distance_efl=stop, after_piece=0)
    return mask, site, stop


def work_grid(spec):
    j = np.tile(np.arange(12), 9)
    a = np.repeat(np.linspace(0, math.radians(spec["halfField"]), 3), 36)
    az = .07 + j*2.399963229728653
    r = np.sqrt((j+.5)/12)/(2*spec["fno"])
    return np.column_stack((r*np.cos(az), r*np.sin(az), np.sin(a), np.cos(a)))


class CPU:
    def __init__(self):
        lib = ct.CDLL(str(DLL))
        self.run = lib.search_cpu_history
        ptr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
        self.run.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr, *([ct.c_double]*4),
                             ct.c_int, ct.c_int, ptr]
        self.run.restype = ct.c_int
        self.threads = min(8, max(1, (os.cpu_count() or 2)//2))
        self.name = f"CPU · {self.threads} threads"

    def search(self, sch, spec, mask, seed, glass, annealing):
        pop, ids, _ = propose(sch, glass, mask, seed)
        d = len(mask)
        grid = work_grid(spec)

        def solve(rows, steps=0):
            if rows.shape[1] != 5*d or grid.shape != (108, 4):
                raise ValueError("Incompatible solver grid.")
            out = np.zeros((len(rows), 2*d+2))
            history = np.zeros((len(rows), (steps+1)*(d+4)))
            status = self.run(len(rows), d, np.ascontiguousarray(rows), grid, out, spec["fno"],
                              math.radians(spec["halfField"]), spec["stop"], spec["efl"], steps,
                              self.threads, history)
            if status:
                raise RuntimeError(f"CPU solver error {status}")
            return out, history.reshape(len(rows), steps+1, d+4)

        slots, selected = refine(pop, ids, mask, seed, sch.plan["shortlist"],
                                 lambda rows: solve(rows)[0][:, 0], annealing)
        if not len(slots):
            return
        local, history = solve(selected, sch.plan["iterations"])
        for i in np.argsort(local[:, 0]):
            j = slots[i]
            if np.isfinite(local[i, 0]):
                yield int(j), ids[j], selected[i, :4*d:4], local[i, 1:], None, history[i]


class GPU:
    def __init__(self):
        from gpu import IrisKernel, generate, driver
        from components import ensure, NVRTC
        driver()
        ensure("gpu")
        self.kernel = IrisKernel(NVRTC)
        self.name = self.kernel.name
        self.generate = generate

    def search(self, sch, spec, mask, seed, glass, annealing):
        data = self.generate(self.kernel, sch, spec, mask, seed, glass, propose, annealing)
        if not len(data["slots"]):
            return
        worst, fraction = metrics(data["dense"])
        five, sparse_fraction = metrics(data["five"])
        for i in np.argsort(worst):
            if fraction[i] < 1. or sparse_fraction[i] < 1.:
                continue
            yield (int(data["slots"][i]), data["glass"][i], data["selected"][i, :4*len(mask):4],
                   data["shape"][i], dict(dense_um=float(worst[i]), five_um=float(five[i])), data['history'][i])


class Search:
    def __init__(self, device):
        self.default = standard()
        self.glass = self.default.rows
        self.selection = None
        self.device = device
        self.backend = {"cpu": CPU, "gpu": GPU}[device]()

    def batch(self, req):
        rows = req.pop("materials", None)
        selection = req.get("catalog_selection")
        if rows is not None:
            if not 1 <= len(rows) <= MAX_ROWS or fingerprint(rows) != selection:
                raise ValueError("Glass selection changed. Reselect the catalog.")
            self.glass = [validate(g, req["catalog_sha256"]) for g in rows]
            self.selection = selection
        if selection is None:
            self.glass, self.selection = self.default.rows, None
        elif selection != self.selection or req["catalog_sha256"] != self.glass[0]["catalog"]:
            raise ValueError("Missing selected glass catalog.")
        spec = {k: float(req[k]) for k in ("efl", "fno", "halfField")}
        if not (1 <= spec["efl"] <= 2000 and .7 <= spec["fno"] <= 64 and 0 <= spec["halfField"] <= 60):
            raise ValueError("Check focal length, F-number and half field.")
        spec.update(conjugate="infinity", ambient=1, count_range=[req["elements"]]*2)
        mask, iris, encoded = layout(req)
        seed = req["seed"]
        starts = 192 if self.device == "cpu" else 512
        sch = Scheduler(dict(starts=starts, shortlist=starts//16, iterations=42))
        results = []
        rejections = {}
        annealing = []
        for slot, ids, z, shape, audit, history in self.backend.search(sch, dict(spec, stop=encoded),
                                                              mask, seed, self.glass, annealing):
            lens = lens_from(dict(spec, stop=iris.get("distance_efl", 0)), mask, ids, z, shape, self.glass)
            if iris["position"] == "internal":
                j = iris["after_surface"]
                a, b = lens["surfaces"][j:j+2]
                stop = lens["stop"]
                stop.update(position="internal", z=a["z"]+iris["fraction"]*(b["z"]-a["z"]))
                stop["r"] *= abs(matrix(lens, 1, True)[0])
            reason = geometry(lens)
            if reason:
                rejections[reason] = rejections.get(reason, 0)+1
                continue
            para = first(lens, spec)
            if para["bfl"] <= 0 or any(abs(para[k]/spec[k]-1) > 1e-8 for k in ("efl", "fno")):
                rejections["first_order"] = rejections.get("first_order", 0)+1
                continue
            results.append(dict(trajectory=history.tolist(), spec=spec, final=lens, topology=mask, iris=iris, first=para,
                                waves_nm=WAVES,
                                provenance=dict(device=self.device, hardware=self.backend.name,
                                                seed=seed, slot=slot, starts=starts, iterations=sch.plan["iterations"],
                                                annealing=METHOD, annealing_rounds=ROUNDS,
                                                demo_catalog=req.get("demo_catalog", self.default.demo if selection is None else False),
                                                catalog_protocol=selection or fingerprint(self.glass),
                                                catalog_name=req.get("catalog_name", self.default.name),
                                                catalog_sha256=self.glass[0]["catalog"], request=req, gpu_audit=audit)))
            if len(results) == 12:
                break
        if not results and not rejections:
            rejections["empty_shortlist"] = 1
        return {"candidates": results, "starts": starts, "rejections": rejections, "annealing": annealing}


def emit(**msg):
    print(json.dumps(msg, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    try:
        service = Search(sys.argv[1])
        emit(ready=service.backend.name)
        for line in sys.stdin:
            emit(**service.batch(json.loads(line)))
    except Exception as exc:
        traceback.print_exc()
        emit(error=str(exc))
        sys.exit(1)
