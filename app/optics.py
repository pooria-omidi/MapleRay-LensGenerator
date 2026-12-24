"""Coaxial spherical lens measurements with the MapleRay spherical kernel."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from math import radians
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE/"engine"))
from build_cpu import DLL
from rays import WAVES, geometry, sag

RAY_COUNT = 7
LIMIT = 25.


class Rejected(ValueError):
    """A proposed lens did not fully transmit the required pupil samples."""


@lru_cache(maxsize=1)
def tracer():
    if not DLL.exists():
        raise RuntimeError("Build the native kernel first by using the Lens Generator launcher.")
    run = ct.CDLL(str(DLL)).trace_lens
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    run.argtypes = [ct.c_int, ct.c_int, arr, ct.c_double, ct.c_int, arr, arr,
                    np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")]
    run.restype = ct.c_int
    return run


def trace_paths(record, samples):
    """Translate a coaxial prescription to physical encounters, including STOP and image.
    Spherical cemented surfaces occur once, with the actual transmitted medium.
    """
    lens, spec = record["final"], record["spec"]
    if tuple(record["waves_nm"]) != WAVES or spec["ambient"] != 1 or spec["conjugate"] != "infinity":
        raise ValueError("This generator requires objects at infinity, air at n=1 and the F, d and C lines.")
    if not (2 <= len(lens["glass"]) <= 8 and 3 <= len(lens["surfaces"]) <= 16):
        raise ValueError("Unsupported number of optical surfaces.")
    problem = geometry(lens)
    if problem:
        raise Rejected("Invalid lens geometry · "+problem.replace("_"," "))
    seq = list(lens["surfaces"])
    stop = lens["stop"]
    row = sum(s["z"] < stop["z"] for s in seq)
    seq.insert(row, dict(z=stop["z"], r=stop["r"], c=0., a4=0., after=0))
    seq.append(dict(z=lens["image"], r=1., c=0., a4=0., after=0))
    origin = seq[0]["z"]
    launch_z = min(0., sag(seq[0],seq[0]["r"]**2))-20.
    data = np.zeros((len(seq),7),dtype=np.float64)
    for i,s in enumerate(seq):
        after = s["after"]
        indices = lens["glass"][after-1]["n"] if after else [1.]*3
        if len(indices)!=3:
            raise ValueError("Three indices are needed for every glass.")
        data[i]=[s["z"]-origin,s["c"],s["r"],s["a4"],*indices]
    if not np.isfinite(data).all() or not np.all(np.diff(data[:,0])>0):
        raise ValueError("Invalid surface sequence or material values.")
    nodes = np.ascontiguousarray(samples, dtype=np.float64)
    if nodes.shape!=(len(nodes),4) or not np.isfinite(nodes).all():
        raise ValueError("Invalid pupil grid.")
    paths = np.full((len(nodes),len(seq)+1,3), np.nan)
    failure = np.zeros(3, dtype=np.int32)
    status = tracer()(len(seq),row,data,launch_z,len(nodes),nodes,paths,failure)
    if status == 2:
        raise Rejected(f"Ray {failure[0]+1} failed to aim at the stop (issue {failure[1]}).")
    if status == 3:
        raise Rejected(f"Ray {failure[0]+1} failed at surface row {failure[1]} (status {failure[2]}).")
    if status or not np.isfinite(paths).all():
        raise Rejected(f"Invalid MapleRay trace (code {status}).")
    paths[:,:,2] += origin
    return paths,row


def pupil(n, phase):
    j = np.arange(n)
    a = phase + j*2.399963229728653
    return np.column_stack((np.cos(a), np.sin(a)))*np.sqrt((j[:, None]+.5)/n)


DENSE = pupil(128, 1.23)
FIVE = pupil(48, .37)
ROTATED = pupil(97, 2.013)
_phi = np.arange(32)*np.pi/16
RIM = np.vstack((np.column_stack((np.cos(_phi), np.sin(_phi))), [0., 0.]))
MERIDIONAL = np.column_stack((np.zeros(RAY_COUNT), np.linspace(-.98, .98, RAY_COUNT)))


@dataclass
class Result:
    record: dict
    paths: np.ndarray               # color, field, pupil, vertex, (z, y), in mm
    spots: np.ndarray               # field, color, pupil, xy relative to common centroid, µm
    rms: np.ndarray                 # 21 fields, µm
    five: np.ndarray                # independent five-field check
    rotated: np.ndarray             # 11 fields on the rotated pupil
    centers: np.ndarray             # image-plane xy, mm
    aim_error: float

    @property
    def worst(self):
        return float(self.rms.max())

    @property
    def passed(self):
        return min(self.rms) > 0 and max(self.worst, self.five.max(), self.rotated.max()) <= LIMIT

    @property
    def lens(self):
        return self.record["final"]

    @property
    def spec(self):
        return self.record["spec"]

    @property
    def groups(self):
        return self.record["topology"].count("A")

    @property
    def catalog_name(self):
        from catalogs import CDGM
        source = self.lens["glass"][0]["catalog"]
        return self.record["provenance"].get("catalog_name", "CDGM" if source == CDGM else source[:10])

    def summary(self):
        return dict(engine="MapleRay / Full STOP / spherical", fields_deg=np.linspace(
                    0, self.spec["halfField"], 21).tolist(), pupil_samples_per_color=128,
                    wavelengths_nm=list(WAVES), centroid_mm=self.centers.tolist(),
                    rms_um=self.rms.tolist(), worst_um=self.worst, five_field_rms_um=self.five.tolist(),
                    five_field_samples_per_color=48, throughput=1., max_stop_error_mm=self.aim_error,
                    rotated_um=self.rotated.tolist(), rim_rays=41*3*33, passed=bool(self.passed),
                    limit_um=LIMIT)


def measure(record):
    """Trace one immutable system through all fields and pupil grids."""
    if any(s["a4"] != 0. for s in record["final"]["surfaces"]):
        raise ValueError("This generator supports spherical and plane surfaces only.")
    samples, runs = [], []
    offset = 0
    for j, angle in enumerate(np.linspace(0., radians(record["spec"]["halfField"]), 41)):
        sections = [RIM]
        if not j % 2:
            sections.append(DENSE)
        if not j % 4:
            sections.append(ROTATED)
        if not j % 10:
            sections.append(FIVE)
        if j in (0, 20, 40):
            sections.append(MERIDIONAL)
        sample = np.vstack(sections)
        for k, w in enumerate(WAVES):
            samples.append(np.column_stack((np.full(len(sample), k),
                                            np.full(len(sample), np.tan(angle)),sample)))
            runs.append((j,k,offset,offset+len(sample)))
            offset += len(sample)
    grid = np.vstack(samples)
    paths,row = trace_paths(record, grid)
    coords = grid[:,2:]
    stop_xy = paths[:, row+1, :2]
    diff = np.linalg.norm(stop_xy-coords*record["final"]["stop"]["r"], axis=1)
    if diff.max() > 1.e-8:
        raise Rejected("Aperture stop targeting error.")
    hits = paths[:, -1, :2]
    dense = np.empty((21, 3, 128, 2))
    sparse = np.empty((5, 3, 48, 2))
    rotated = np.empty((11, 3, 97, 2))
    drawing = np.empty((3, 3, RAY_COUNT, paths.shape[1], 2))
    for j, k, lo, hi in runs:
        lo += len(RIM)
        if not j % 2:
            dense[j//2, k] = hits[lo:lo+128]
            lo += 128
        if not j % 4:
            rotated[j//4, k] = hits[lo:lo+97]
            lo += 97
        if not j % 10:
            sparse[j//10, k] = hits[lo:lo+48]
            lo += 48
        if j in (0, 20, 40):
            drawing[k, j//20] = paths[lo:hi, :, :][:, :, [2, 1]]
    centers = dense.mean(axis=(1, 2))
    spots = (dense-centers[:, None, None, :])*1000.
    rms = np.sqrt((spots*spots).sum(-1).mean((1, 2)))
    five = np.sqrt(sparse.var((1, 2)).sum(-1))*1000.
    extra = np.sqrt(rotated.var((1, 2)).sum(-1))*1000.
    gpu = record["provenance"].get("gpu_audit")
    if gpu and max(abs(gpu["dense_um"]-rms.max()), abs(gpu["five_um"]-five.max())) > 1.e-5:
        raise Rejected("MapleRay and CUDA disagree on the measured RMS.")
    return Result(record, drawing, spots, rms, five, extra, centers, float(diff.max()))
