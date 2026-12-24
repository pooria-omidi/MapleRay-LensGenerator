"""Native variable-stop prescriptions. Convert the physical iris to the U2 tensor convention at input time."""
import numpy as np

from .j1 import inputs,recipes
from .j1_stops import StopInAir,internal_stop_view,first_order
from .unified.record import check
from .unified.legacy import convert
from .unified.compiler import PermissionCompiler
from .unified.tensor import pack_views


def optics(chain,origin_z=0.):
    m=np.eye(2)
    n=1.
    z=origin_z
    for s in chain["surfaces"]:
        a=s["after"]
        new=chain["glass"][a-1]["n"][1] if a else 1.
        m=np.array([[1.,0.],[(n-new)*s["c"],1.]])@np.array([[1.,(s["z"]-z)/n],[0.,1.]])@m
        n,z=new,s["z"]
    return m


def parameters(record,table):
    # The initial proposal, fitted metrics, file identifiers and eligibility decisions are absent here.
    lens=record["prescription"]
    d=record["specification"]
    spec=d["conditions"]
    stop=lens["stop"]
    where=d["iris"]
    ss=lens["surfaces"]
    check(ss[0]["z"]==0 and len(ss)>2 and
          all(s["a4"]==0 and s["r"]>0 and abs(s["c"]*s["r"])<1 for s in ss),"spherical chain")
    M=optics(lens)
    check(M[1,0]<0 and -M[0,0]/M[1,0]>0,"focal power")
    location=None
    if where["position"]=="internal":
        j=where["after_surface"]
        location=StopInAir(j,where["fraction"])
        check(0<=j<len(ss)-1 and not ss[j]["after"] and 0<where["fraction"]<1 and
              sum(bool(s["after"]) for s in ss[:j+1])==where["after_piece"],"internal stop host")
        P=optics(dict(surfaces=ss[:j+1],glass=lens["glass"]))
        A=P[0,0]+(stop["z"]-ss[j]["z"])*P[1,0]
        check(.15<A<4 and stop["position"]=="internal","near singular entrance pupil")
        entrance_radius=stop["r"]/abs(A)
    else:
        check(where["position"]==stop["position"]=="front" and stop["z"]<0 and where["after_piece"]==0,
              "front stop")
        entrance_radius=stop["r"]
    # The frozen serializer uses an entrance-plane chart. For an internal stop this plane
    # is only an intermediate coordinate reference. It is neither serialized nor fed to the model.
    # A placement-specific physical STOP, PUPIL, graph edge and relative distances replace it in pack().
    axis_z=stop["z"] if location is None else -max(s["r"] for s in ss)-1.
    # The legacy projection accepts only the minimal glass ID and the F/d/C triplet.
    # It then restores the catalog fields from the pinned material registry.
    glass=[{k:g[k] for k in ("row","name","nd","vd","n")} for g in lens["glass"]]
    basis=dict(lens,glass=glass,stop=dict(position="front",z=axis_z,r=entrance_radius))
    # Compose the reference translation at the first surface to match the order
    # of the legacy serializer. Check the equivalent factored form *before*
    # dividing by a near-zero D. The physical iris remains in lens["stop"].
    B,D=optics(lens,axis_z)[:,1]
    check(np.allclose([B,D],M[:,1]-axis_z*M[:,0],rtol=1e-12,atol=1e-12),
          "inconsistent reference translation")
    check(abs(D)>1.e-10 and entrance_radius>0,"basis")
    env=d["settings"]
    audit=dict(exit_from_last_mm=-B/D,exit_diameter_mm=2*entrance_radius/abs(D),
               entrance_diameter_mm=2*entrance_radius,image_z_mm=lens["image"],
               temperature_setting_C=env["temperature_C"],pressure_setting_atm=env["pressure_atm"],
               env_adjust=env["adjust"])
    projected=convert(dict(final=basis,spec=spec,waves_nm=d["waves_nm"],catalog_sha256=d["catalog"]),
                      audit,table,d["grid"],d["protocol"])
    projected.validate()
    for raw,bound in zip(lens["glass"],projected.prescription["materials"],strict=True):
        check(raw["model"]==bound["model"] and raw["coefficients"]==bound["coefficients"]
              and raw["catalog"]==d["catalog"],"native material drift")
    return projected,location


def pack(batch,*,pad_to=None,table):
    """Batch of (case, recipe), homogeneous in task and front/internal mode for RMS."""
    prepared=[]
    modes=[]
    compiler=PermissionCompiler()
    for case,recipe in batch:
        state,where=parameters(case,table)
        check(recipe in set(recipes(state)),"not applicable")
        public=inputs(state,recipe,compiler)
        if recipe.task=="rms" and where is not None:
            q=first_order(public["sides"][0],where)
            stop=case["prescription"]["stop"]
            check(abs(q["z_mm"]-stop["z"])<1e-8 and abs(q["radius_mm"]-stop["r"])<1e-8,"iris encoding")
            modes.append(where)
        else:
            if recipe.task!="rms":
                check("stop" not in public["sides"][0] and "entrance" not in public["sides"][0],
                      "hidden stop")
            modes.append(None)
        prepared.append(public)
    check(all(q is None for q in modes) or all(q is not None for q in modes),"separate RMS stop modes")
    raw=pack_views(prepared,pad_to=pad_to)
    return internal_stop_view(raw,prepared,modes)[0] if modes[0] is not None else raw
