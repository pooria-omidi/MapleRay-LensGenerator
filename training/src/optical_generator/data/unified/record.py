"""U1 canonical records. IDs and evidence remain outside all network views."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import math

import numpy as np

SCHEMA = "optical.record.u1.1"
UNITS = dict(length="mm", curvature="mm^-1", angle="rad", wavelength="nm",
             rms="um", pressure="Pa", temperature="degC", frequency="lp/mm")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf8")


def key(value):
    return sha256(encode(value)).hexdigest()


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def coordinates(surfaces):
    """Relative to vertex one. A cut blocks every downstream absolute position."""
    z = 0.
    result = []
    for s in surfaces:
        result.append(z)
        dz = s["interval_mm"]
        z = None if z is None or dz is None else z + dz
    return result


def pupil(surfaces, glass, stop, wave):
    """Reference wavelength, front stop, air on both sides. Unavailable at infinity."""
    mat = np.eye(2)
    gap, n = -stop["z_mm"], 1.
    for s in surfaces:
        if gap is None:
            return None
        after = s["after"]
        nxt = glass[after-1]["n"][wave] if after else 1.
        mat = np.array([[1,0],[(n-nxt)*s["c_mm_inv"],1]]) @ np.array([[1,gap/n],[0,1]]) @ mat
        gap,n = s["interval_mm"],nxt
    b,d = mat[:,1]
    if abs(d)<1e-12:
        return None
    return dict(z_from_last_mm=-b/d, diameter_mm=2*stop["radius_mm"]/abs(d), method="paraxial")


@dataclass(frozen=True)
class OpticalState:
    configuration_id: str
    stage: str
    design: dict
    structure: dict
    prescription: dict
    environment: dict
    illumination: dict
    aperture: dict
    imaging: dict
    protocol: dict
    grades: dict

    @property
    def snapshot_id(self):
        return key(asdict(self))

    def validate(self):
        ss = self.prescription["surfaces"]
        glass = self.prescription["materials"]
        waves = self.illumination["waves"]
        starts = [i for i,s in enumerate(ss) if s["after"]]
        check(self.configuration_id and self.stage in ("current","displaced") and len(ss)>=2 and len(starts)>=2
              and not ss[-1]["after"] and starts[0]==0,"invalid state")
        check(self.structure==topology(ss),"surface order/element ownership")
        check(self.design["conjugate"]=="infinity" and self.environment["ambient_n"]==1
              and self.design["efl_mm"]>0 and self.design["fno"]>0,"unsupported U1 domain")
        for i,s in enumerate(ss):
            dz = s["interval_mm"]
            check((i==len(ss)-1 and dz is None) or
                  (i<len(ss)-1 and finite(dz) and dz>0),"axial interval")
            check(type(s["after"]) is int and 0<=s["after"]<=len(glass)
                  and s["type"]=="sphere" and finite(s["c_mm_inv"]) and s["frame"]=="coaxial"
                  and s["a4_mm_inv3"]==0,"unsupported surface")
        check(len(waves)>0 and sum(w["primary"] for w in waves)==1
              and len({w["nm"] for w in waves})==len(waves),"wave set")
        for w in waves:
            check(w["nm"]>0 and w["weight"]>=0,"wavelength")
        check(sum(w["weight"] for w in waves)>0 and self.illumination["fields"]
              and all(f["weight"]>=0 and abs(f["y_rad"])<math.pi/2 for f in self.illumination["fields"])
              and sum(f["weight"] for f in self.illumination["fields"])>0,"field or wave weights")
        check(self.illumination["aiming"]=="front_stop_direct" and
              self.illumination["field_type"]=="object_angle" and
              all(f["x_rad"]==0 for f in self.illumination["fields"]) and
              self.illumination["pupil_xy"] and all(x*x+y*y<=1+1e-12
              for x,y in self.illumination["pupil_xy"]),"launch domain")
        for g in glass:
            check(g["nd"]>1 and g["vd"]>0 and len(g["n"])==len(waves)
                  and all(finite(x) and x>1 for x in g["n"]),"glass grid")
        masks = self.aperture["masks"]
        check(len(masks)==len(ss),"aperture length")
        for i,m in enumerate(masks):
            if m is not None:
                check(m["face"]==i and m["shape"]=="circle" and m["clear_mm"]>0
                      and 0<=m["inner_mm"]<m["clear_mm"],"mask binding")
        stop = self.aperture["stop"]
        if stop is not None:
            check(stop["position"]=="front" and stop["z_mm"]<0 and stop["radius_mm"]>0,"STOP")
        if self.imaging["image"] is not None:
            check(self.imaging["image"]["z_mm"]>coordinates(ss)[-1],"image location")
        check(set(self.grades.values()) <= {"D0","D1","D2","D3"},"field grade")
        encode(asdict(self))
        return self


def topology(ss):
    starts = [i for i,s in enumerate(ss) if s["after"]]
    groups, gaps = [], []
    for j,i in enumerate(starts):
        if not j or i!=starts[j-1]+1:
            groups.append([])
            if j:
                gaps.append([i-1,i])
        groups[-1].append(j)
    return dict(order=list(range(len(ss))), element_faces=[[i,i+1] for i in starts],
                groups=groups, gaps=gaps, stop_ref="front")


@dataclass(frozen=True)
class UnifiedOpticalRecord:
    """One family. Multiple physical states, independent results bound to exact states."""
    states: tuple[OpticalState,...]
    measurements: tuple[dict,...]
    provenance: dict

    def validate(self):
        refs = {s.validate().snapshot_id:s for s in self.states}
        check(refs and len(refs)==len(self.states),"duplicate state")
        local = self.provenance["release"]=="local_j1"
        check((self.provenance["release"]=="review_only" or local) and self.provenance["split"] in
              ("train","validation","test") and self.provenance["family"],"record provenance")
        if local:
            check(self.provenance["split"] in ("train","validation") and
                  self.provenance.get("campaign")=="optical.j1.v1" and
                  self.provenance.get("batch_group") and len(self.states)==len(self.measurements)==1 and
                  self.measurements[0]["status"]=="measured" and self.measurements[0]["engine"]=="Zemax",
                  "J1 requires one measured local state")
        for m in self.measurements:
            check(m["snapshot_ref"] in refs and m["status"] in ("measured","blocked")
                  and m["engine"] and m["engine_version"] and m["units"]==UNITS
                  and refs[m["snapshot_ref"]].protocol==m["protocol"]
                  and (m["status"]=="measured")==bool(m["labels_ref"]),"orphan or blocked measurement")
        return self

    def state(self, snapshot_id):
        for state in self.states:
            if state.snapshot_id==snapshot_id:
                return state
        raise ValueError("snapshot not found")

    def to_dict(self):
        self.validate()
        return dict(schema=SCHEMA, units=UNITS, states=[dict(snapshot_id=s.snapshot_id,**asdict(s))
                    for s in self.states], measurements=list(self.measurements), provenance=self.provenance)

    @classmethod
    def from_dict(cls,d):
        check(d["schema"]==SCHEMA and d["units"]==UNITS,"record schema or units")
        states=[]
        for raw in d["states"]:
            s=OpticalState(**{k:v for k,v in raw.items() if k!="snapshot_id"})
            check(s.snapshot_id==raw["snapshot_id"],"state digest")
            states.append(s)
        return cls(tuple(states),tuple(d["measurements"]),d["provenance"]).validate()
