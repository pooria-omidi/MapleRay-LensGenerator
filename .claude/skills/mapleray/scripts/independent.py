"""Re-trace a spherical design without MapleRay's compiled kernel.

Written from Snell's law and the exported prescription alone (NumPy only). Aims
rays at the physical stop with a finite-difference Newton iteration, then compares
RMS radius, distortion and focal length with the stored MapleRay measurements.
Covers Infinity and Finite spherical designs. The other systems carry their own
Python replay inside the engine (see evidence in their exports).
"""
import json
import sys

import numpy as np

GOLDEN = 2.399963229728653


def disk(n, phase):
    j = np.arange(n)
    r = np.sqrt((j+.5)/n)
    return np.column_stack((r*np.cos(phase+j*GOLDEN), r*np.sin(phase+j*GOLDEN)))


def propagate(p, d, faces, planes):
    """Return positions at the requested z planes (stop, image) in sequence."""
    out, before = [], 1.
    for vertex, c, semi, index in faces:
        while planes and planes[0] < vertex:
            out.append(p+d*((planes[0]-p[:, 2:])/d[:, 2:]))
            planes = planes[1:]
        q = p-[0., 0., vertex]
        # c|q+td|^2 - 2(q+td)_z = 0, taking the root near the vertex.
        half = d[:, 2]-c*(q*d).sum(1)
        const = c*(q*q).sum(1)-2*q[:, 2]
        t = const/(half+np.sqrt(half*half-c*const))
        p = p+d*t[:, None]
        if np.hypot(p[:, 0], p[:, 1]).max() > semi*(1+1e-9)+1e-9:
            raise ValueError("A ray exceeds a clear aperture.")
        normal = np.array([0., 0., 1.])-c*(p-[0., 0., vertex])
        ratio = before/index
        cosine = (d*normal).sum(1)
        root = np.sqrt(1-ratio*ratio*(1-cosine*cosine))
        d = ratio*d+(root-ratio*cosine)[:, None]*normal
        before = index
    for z in planes:
        out.append(p+d*((z-p[:, 2:])/d[:, 2:]))
    if not np.isfinite(out).all():
        raise ValueError("A ray failed to refract.")
    return out


def trace(design, field, colour, xy):
    lens, spec = design["final"], design["spec"]
    stop, front = lens["stop"], lens["surfaces"][0]["z"]
    faces = [(s["z"], s["c"], s["r"], lens["glass"][s["after"]-1]["n"][colour] if s["after"] else 1.)
             for s in lens["surfaces"]]
    open_faces = [(z, c, np.inf, n) for z, c, _, n in faces]
    target = xy*stop["r"]
    finite = spec["conjugate"] == "finite"

    def launch(v):
        if finite:     # v is the ray slope from a point on the object
            p = np.tile([0., field, front-spec["object_distance_mm"]], (len(v), 1))
            d = np.column_stack((v, np.ones(len(v))))
        else:          # v is the ray height on a plane in front of the lens
            p = np.column_stack((v, np.full(len(v), front-20.)))
            d = np.tile([0., np.tan(np.radians(field)), 1.], (len(v), 1))
        return p, d/np.linalg.norm(d, axis=1, keepdims=True)

    def at_stop(v):
        return propagate(*launch(v), open_faces, [stop["z"], lens["image"]])[0][:, :2]

    # Start from the paraxial-free guess: straight line to the stop.
    if finite:
        v = (target-[0., field])/(stop["z"]-front+spec["object_distance_mm"])
    else:
        v = target-[0., np.tan(np.radians(field))*(stop["z"]-front+20.)]
    h = 1e-6 if finite else 1e-4
    for _ in range(12):
        e = at_stop(v)-target
        if np.abs(e).max() < 1e-11:
            break
        jx = (at_stop(v+[h, 0.])-at_stop(v-[h, 0.]))/(2*h)
        jy = (at_stop(v+[0., h])-at_stop(v-[0., h]))/(2*h)
        jac = np.stack((jx, jy), axis=2)
        v = v-np.linalg.solve(jac, e[:, :, None])[:, :, 0]
    error = np.abs(at_stop(v)-target).max()
    if not error < 1e-8:
        raise ValueError(f"Stop aiming did not converge ({error:g} mm).")
    return propagate(*launch(v), faces, [stop["z"], lens["image"]])[1][:, :2]


def rms(design, fields, xy):
    result = []
    for f in fields:
        hits = np.vstack([trace(design, f, k, xy) for k in range(3)])
        result.append(1000*np.sqrt(((hits-hits.mean(0))**2).sum(1).mean()))
    return np.array(result)


def focal_length(design):
    """Reduced-angle ray at unit height, d line."""
    y, u, n, z = 1., 0., 1., design["final"]["surfaces"][0]["z"]
    for s in design["final"]["surfaces"]:
        y += u*(s["z"]-z)/n
        after = design["final"]["glass"][s["after"]-1]["n"][1] if s["after"] else 1.
        u -= y*(after-n)*s["c"]
        n, z = after, s["z"]
    return -1/u


def check(data):
    """Compare one exported spherical design. Raises ValueError on a failed trace."""
    design, seen = data["design"], data["verification"]
    finite = design["spec"]["conjugate"] == "finite"
    fields = np.array(seen["object_heights_mm" if finite else "fields_deg"])
    mine = rms(design, fields, disk(128, 1.23))
    dense = rms(design, fields[::4], disk(1200, .4))
    chief = np.array([trace(design, f, 1, np.zeros((1, 2)))[0, 1] for f in fields])
    delta = float(np.abs(mine-seen["rms_um"]).max())
    height = float(np.abs(chief-np.array(data["chief_d"]["height_mm"])[::2]).max())
    efl = focal_length(design)
    efl_error = float(abs(efl/design["spec"]["efl"]-1))
    return dict(method="separate NumPy vector Snell trace", rays=int(len(fields)*3*128+len(dense)*3*1200),
                max_rms_um=float(mine.max()), max_rms_difference_um=delta,
                max_chief_height_difference_mm=height, efl_mm=float(efl), efl_relative_error=efl_error,
                max_rms_1200_rays_um=float(dense.max()),
                agrees=bool(delta < 1e-6 and height < 1e-8 and efl_error < 1e-8))


if __name__ == "__main__":
    good = True
    for name in sys.argv[1:]:
        with open(name, encoding="utf-8") as f:
            data = json.load(f)
        if "design" not in data:
            sys.exit(f"{name}: not a spherical design export from design.py")
        report = check(data)
        good &= report["agrees"]
        print(name, json.dumps(report, indent=2))
    sys.exit(0 if good else 1)
