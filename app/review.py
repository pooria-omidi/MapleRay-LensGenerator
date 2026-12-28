"""Optical diagnostics and run-local geometry comparisons for spherical systems."""
from collections import Counter
import numpy as np
from rays import matrix, sag


def first_order(lens):
    """Reduced-angle matrices between bounding vertices, including cemented faces."""
    rows = []
    def append(name, faces):
        z = faces[0]["z"]
        local = dict(lens, surfaces=[dict(s, z=s["z"]-z) for s in faces])
        a,b,c,d = matrix(local)
        rows.append(dict(name=name, elements=sum(bool(s["after"]) for s in faces),
                         A=a, B_mm=b, C_per_mm=c, D=d, power_diopters=-1000*c,
                         efl_mm=-1/c if abs(c)>1.e-12 else None))
    faces = lens["surfaces"]
    append("System", faces)
    start = 0
    for i,s in enumerate(faces):
        if not s["after"]:
            append(f"Group {len(rows)}", faces[start:i+1])
            start = i+1
    return rows


UPPER = ("ratio", "slope", "rms", "diameter", "distortion", "chief", "track")


def geometric_checks(result):
    faces = result.lens["surfaces"]
    stop = dict(result.lens["stop"], c=0.)
    centers, edges, ratios, slender, gaps, clear = [], [], [], [], [], []
    def spacing(a, b):
        center = b["z"]-a["z"]
        q = min(a["r"], b["r"])**2
        return center, center+sag(b,q)-sag(a,q)
    for a,b in zip(faces, faces[1:]):
        ct, et = spacing(a,b)
        if a["after"]:
            centers.append(ct)
            edges.append(et)
            ratios.append(max(ct/et, et/ct))
            slender.append(2*max(a["r"],b["r"])/ct)
        else:
            gaps.append(min(ct, et))
    for face in faces:
        clear.append(min(spacing(*sorted((stop,face),key=lambda s:s["z"]))))
    return dict(center=min(centers), edge=min(edges), ratio=max(ratios),
                diameter=max(slender), air=min(gaps,default=None), clearance=min(clear),
                slope=max(abs(s["c"])*s["r"] for s in faces),
                rms=float(max(result.worst,result.five.max(),result.rotated.max())))


def measurements(result):
    # At infinity use a rectilinear projection. The finite reference includes
    # the sign of the paraxial magnification at the prescribed object distance.
    source = np.linspace(0., result.span, 41)
    ideal = (source*result.record["first"]["paraxial_magnification"] if result.finite else
             result.spec["efl"]*np.tan(np.deg2rad(source)))
    usable = np.abs(ideal) > 1.e-10
    distortion = None
    if usable.any():
        distortion = 100.*float(np.abs(result.chief[usable,0]/ideal[usable]-1.).max())
    faces = result.lens["surfaces"]
    return dict(geometric_checks(result), distortion=distortion, chief=float(result.chief[:,1].max()),
                track=result.lens["image"]-faces[0]["z"],
                image_gap=result.lens["image"]-faces[-1]["z"])


def failed(metrics, limits):
    return [k for k,v in limits.items() if metrics[k] is not None
            and (metrics[k]-v)*(1 if k in UPPER else -1)>1.e-8]


def signature(result):
    lens = result.lens
    f = result.spec["efl"]
    faces = lens["surfaces"]
    stop = lens["stop"]["z"]
    pos = sum(bool(s["after"]) and s["z"]<stop for s in faces)
    sizes = result.record["topology"].rstrip("A").split("A")
    label = "·".join(str(len(g)) for g in sizes)+f" / S{pos}"
    # Scale so that max distance <= 1 corresponds to the two geometric tolerances.
    v = [s["c"]*f/.05 for s in faces]
    v.extend((z-faces[0]["z"])/f/.004 for z in [*(s["z"] for s in faces), stop])
    return label, np.asarray(v)


class Diversity:
    """Incremental complete-link groups in deterministic generation order."""
    def __init__(self):
        self.classes = []
        self.topologies = Counter()

    def add(self, result, deduplicate=False):
        label, vector = signature(result)
        for i,(name, members) in enumerate(self.classes, 1):
            if name == label and all(np.abs(v-vector).max()<=1 for v in members):
                if deduplicate:
                    return None
                members.append(vector)
                break
        else:
            self.classes.append((label,[vector]))
            i = len(self.classes)
        self.topologies[label] += 1
        return i

    def summary(self):
        sizes = [len(g) for _,g in self.classes]
        return dict(topologies=dict(self.topologies), class_sizes=sizes,
                    effective_classes=sum(sizes)**2/max(1,sum(x*x for x in sizes)))


def snapshot(result):
    r = result.record
    return dict(design={k:v for k,v in r.items() if k!="trajectory"},
                dls=r.get("trajectory",[]), verification=result.summary(),
                first_order=first_order(result.lens), checks=measurements(result),
                chief_d=dict(height_mm=result.chief[:,0].tolist(), incidence_deg=result.chief[:,1].tolist()))
