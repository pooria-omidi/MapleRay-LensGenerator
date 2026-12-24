"""One-way projection. No label, eligibility, measurement or job argument."""
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np

from .legacy import ROOT, POLICY
from .record import check, coordinates, finite, key, topology

APPROVED = "fc59f7bfba3b1aeafe32162b1efa0cf3a25baa35730e3cf4b54fded8c6de119b"


def unique(pairs):
    check(len(dict(pairs))==len(pairs),"duplicate policy key")
    return dict(pairs)


def take(obj, keys):
    return {k:deepcopy(obj[k]) for k in keys.split()}


def material(g):
    return take(g,"nd vd n partial_gF")


def geometry(s, task, k, paths):
    ss = s.prescription["surfaces"]
    elements = s.structure["element_faces"]
    if task in ("T1","T4","T5"):
        check(0<k<len(elements),"gap position")
        cut = elements[k][0]-1
        check(not ss[cut]["after"],"gap must be air")
    if task=="T2":
        check(1<=k<=len(elements),"prefix length")
        ss = ss[:elements[k-1][1]+1]
    if task=="T7":
        check(1<=k<=len(ss),"ray target")
        ss = ss[:k]
    if task=="T9":
        check(0<=k<len(elements),"split target")
    faces, local, materials = [], {}, []
    for i,r in enumerate(ss):
        f = take(r,"type frame c_mm_inv a4_mm_inv3 interval_mm after")
        if i==len(ss)-1:
            f["interval_mm"] = None
            if task in ("T2","T7"):
                f["after"] = None  # neither class nor exit medium at prefix boundary
        if task=="T1" and i==cut:
            f["interval_mm"] = None
        a = f["after"]
        if a:
            if a not in local:
                materials.append(material(s.prescription["materials"][a-1]))
                local[a] = len(materials)
            f["after"] = local[a]
        faces.append(f)
    graph = topology(faces)
    graph.pop("stop_ref")
    result = dict(surfaces=faces,materials=materials,structure=graph)
    if paths:
        z = coordinates(faces)
        ref = next(i for i,w in enumerate(s.illumination["waves"]) if w["primary"])
        opl = 0.
        for i,f in enumerate(faces):
            f.update(z_mm=z[i],axial_opl_mm=opl)
            d,a = f["interval_mm"],f["after"]
            if d is None or opl is None:
                opl = None
            else:
                opl += d*(materials[a-1]["n"][ref] if a else 1.)
    return result


def project(state, rule, task, k):
    allow = set(rule["public"]+rule.get("conditional",[])+rule["derived"])-set(rule.get("masked",[]))
    out = geometry(state,task,k,"paths" in allow)
    if "design" in allow:
        out["design"] = take(state.design,"efl_mm fno conjugate half_field_rad")
    if "media" in allow:
        out["environment"] = take(state.environment,"ambient_n object_n image_n index_basis")
    a = state.aperture
    if "stop" in allow and a["stop"] is not None:
        stop = a["stop"]
        out["stop"] = take(stop,"position z_mm radius_mm center_mm rotation_rad")
        out["entrance"] = dict(z_mm=stop["z_mm"],diameter_mm=2*stop["radius_mm"])
    if "masks" in allow:
        out["masks"] = [take(m,"face shape clear_mm inner_mm offset_mm rotation_rad mechanical_mm")
                        if m and m["origin"] in ("specified","solved_envelope") else None
                        for m in a["masks"][:len(out["surfaces"])]]
    image = state.imaging["image"]
    if "image" in allow and image and image["mode"]=="fixed":
        out["image"] = take(image,"z_mm reference curvature offset_mm tilt_rad mode")
        out["image"]["from_last_mm"] = image["z_mm"]-out["surfaces"][-1]["z_mm"]
    if "sampling" in allow:
        spec = state.illumination
        check(spec["aiming"]=="front_stop_direct" and spec["field_type"]=="object_angle",
              "unsupported launch protocol")
        fields = [take(f,"x_rad y_rad h weight reference") for f in spec["fields"]]
        waves = [take(w,"nm weight primary") for w in spec["waves"]]
        sampling = dict(fields=fields,waves=waves,pupil_xy=deepcopy(spec["pupil_xy"]),
                        aiming=spec["aiming"],field_type=spec["field_type"],beam="parallel")
        if "weights" in allow:
            weights = np.outer([f["weight"] for f in fields],[w["weight"] for w in waves])
            check(weights.sum()>0 and np.min(weights)>=0,"field or spectral weight")
            sampling["weights"] = (weights/weights.sum()).tolist()
        out["sampling"] = sampling
    if "merit" in allow:
        out["merit"] = take(state.protocol,"centroid aggregation direction tie_um frequency_lp_mm")
        out["merit"]["gates"] = take(state.protocol["gates"],
            "efl_relative fno_relative max_rms_um min_clearance_mm min_throughput_per_wave positive_bfl")
    return out


def complete_aperture(side):
    return "stop" in side and len(side.get("masks",[]))==len(side["surfaces"]) and all(side["masks"])


def complete_image(side):
    return complete_aperture(side) and "image" in side and "sampling" in side and "merit" in side


class PermissionCompiler:
    def __init__(self, path=ROOT/POLICY):
        cfg = json.loads(Path(path).read_bytes(),object_pairs_hook=unique)
        check(key(cfg)==APPROVED,"unapproved policy")
        self._cfg = cfg

    def compile(self, channel, states, query):
        check(key(self._cfg)==APPROVED and channel in self._cfg["channels"],"policy/channel")
        rule = self._cfg["channels"][channel]
        t = channel.split(".")[0]
        k = query["position"]
        check(type(k) is int and len(states)==(2 if t in ("T6","T8") else 1),"query arity")
        if t in ("T3","T6","T8"):
            check(k==0,"nonlocal query")
        check(all(s.stage=="current" or (t=="T5" and s.stage=="displaced") for s in states),
              "future snapshot")
        sides = [project(s,rule,t,k) for s in states]
        q = dict(position=k)
        if len(sides)==2:
            check(sides[0]["merit"]==sides[1]["merit"] and
                  all(sides[0]["sampling"][f]==sides[1]["sampling"][f]
                      for f in ("waves","pupil_xy","weights","aiming","field_type")),
                  "different pair protocols")
        if channel in ("T3.rms_um","T8.worst_rms"):
            check(all(complete_image(s) for s in sides),"fixed-plane conditions missing")
        if t=="T4":
            check(finite(query["step_mm"]),"step")
            q["step_mm"] = query["step_mm"]
        if t=="T5":
            lo,hi = query["bounds_mm"]
            check(k==query["element_index"] and finite(lo) and finite(hi) and lo<=0<=hi
                  and type(query["writable"]) is bool,"travel")
            q.update(bounds_mm=[lo,hi],writable=query["writable"])
        if t=="T7":
            check(complete_aperture(sides[0]),"ray aperture missing")
            q.update(wave_index=next(i for i,w in enumerate(sides[0]["sampling"]["waves"])
                                     if w["primary"]),target_face=k-1)
        if t=="T9":
            g = query["material_id"]
            check(query["action"]=="split" and k==query["element_index"] and
                  0<query["fraction"]<1 and type(g) is int and
                  1<=g<=len(states[0].prescription["materials"]),"split rule")
            q.update(action="split",fraction=query["fraction"],new_face="plane",
                     radius_rule="min_adjacent",rear=material(states[0].prescription["materials"][g-1]))
        public = dict(channel=channel,scale_mm=self._cfg["scale_mm"],sides=sides,query=q)
        return public


def public_key(view):
    return key([APPROVED,view])


def launch_blocks(view, block=256):
    """Columns h, px, py, x/y/z in mm at STOP, l/m/n, nm, incident index."""
    check(view["channel"]=="T7.hit_xyz" and type(block) is int and block>0,"launch request")
    side = view["sides"][0]
    stop,sampling = side["stop"],side["sampling"]
    wave = sampling["waves"][view["query"]["wave_index"]]["nm"]
    r = stop["radius_mm"]
    rows = []
    for f in sampling["fields"]:
        check(f["x_rad"]==0,"meridional pilot only")
        for px,py in sampling["pupil_xy"]:
            rows.append([f["h"],px,py,px*r,py*r,stop["z_mm"],0.,math.sin(f["y_rad"]),
                         math.cos(f["y_rad"]),wave,side["environment"]["object_n"]])
            if len(rows)==block:
                yield np.asarray(rows,dtype=np.float64)
                rows = []
    if rows:
        yield np.asarray(rows,dtype=np.float64)
