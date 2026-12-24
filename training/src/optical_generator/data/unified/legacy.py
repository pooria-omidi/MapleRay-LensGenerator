"""Project a complete prescription into the existing input tensor convention."""
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .record import OpticalState, check, topology, pupil

ROOT = Path(__file__).resolve().parents[4]
POLICY = Path("configs/small_v3/u1_visibility.yaml")


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def _glass(g, table, catalog):
    c = table[g["row"]]
    check(c["name"]==g["name"] and catalog==c["catalog_sha256"] and
          [float(c[k]) for k in ("nd","Vd","nF","nd_formula","nC")]==
          [g["nd"],g["vd"],*g["n"]],"catalog drift")
    return dict(**g, model=c["model"], coefficients=json.loads(c["coefficients_json"]),
                range_nm=[1000*float(c[k]) for k in ("min_um","max_um")],
                partial_gF=float(c["P_gF"]), thermal=None)


def convert(row, audit, table, grid, protocol):
    final, spec = row["final"], row["spec"]
    raw, front = final["surfaces"], final["stop"]
    check(raw[0]["z"]==0 and front["position"]=="front" and
          row["waves_nm"]==[486.1327,587.5618,656.2725],"reference frame or wavelengths")
    surfaces = [dict(type="sphere",frame="coaxial",c_mm_inv=s["c"],after=s["after"],
                     a4_mm_inv3=s["a4"],interval_mm=raw[i+1]["z"]-s["z"] if i+1<len(raw) else None)
                for i,s in enumerate(raw)]
    materials = [_glass(g, table,row["catalog_sha256"]) for g in final["glass"]]
    stop = dict(position="front",z_mm=front["z"],radius_mm=front["r"],
                center_mm=[0.,0.],rotation_rad=0.)
    masks = [dict(face=i,shape="circle",clear_mm=s["r"],inner_mm=0.,offset_mm=[0.,0.],
                  rotation_rad=0.,mechanical_mm=None,origin="solved_envelope") for i,s in enumerate(raw)]
    exit_pupil = pupil(surfaces,materials,stop,1)
    for a,b in [(exit_pupil["z_from_last_mm"],"exit_from_last_mm"),
                (exit_pupil["diameter_mm"],"exit_diameter_mm"),(2*front["r"],"entrance_diameter_mm"),
                (final["image"],"image_z_mm")]:
        check(abs(a-float(audit[b]))<1e-8,"field census mismatch "+b)
    angle = math.radians(spec["halfField"])
    fields = [dict(x_rad=0.,y_rad=angle*h,h=h,weight=1.,reference=i in (0,10,20))
              for i,h in enumerate(grid["h"])]
    waves = [dict(nm=w,weight=1.,primary=i==1,source_intensity=None,response=None)
             for i,w in enumerate(row["waves_nm"])]
    return OpticalState(
        "single","current",
        dict(conjugate=spec["conjugate"],efl_mm=spec["efl"],fno=spec["fno"],half_field_rad=angle,
             na=None,magnification=None,count_range=spec["count_range"],tolerances=None),
        topology(surfaces),dict(surfaces=surfaces,materials=materials),
        dict(ambient_n=spec["ambient"],object_n=1.,image_n=1.,index_basis="catalog_relative_air",
             temperature_C=None,pressure_Pa=None,
             zmx_settings=dict(temperature_C=float(audit["temperature_setting_C"]),
                               pressure_Pa=float(audit["pressure_setting_atm"])*101325.,
                               adjust=bool(int(audit["env_adjust"])))),
        dict(fields=fields,field_type="object_angle",weight_basis="uniform_sampling",
             waves=waves,source_spectrum=None,pupil_xy=grid["xy"],aiming="front_stop_direct",
             beam=dict(type="parallel",reference_nm=waves[1]["nm"],center_mm=[0.,0.],
                       directions=[[0.,math.sin(f["y_rad"]),math.cos(f["y_rad"])] for f in fields])),
        dict(stop=stop,masks=masks,entrance=dict(z_mm=front["z"],diameter_mm=2*front["r"]),
             exit=exit_pupil),
        dict(image=dict(z_mm=final["image"],reference="first_vertex",curvature=0.,
                        offset_mm=[0.,0.],tilt_rad=[0.,0.],mode="fixed"),detector=None,travel_mm=None),
        protocol,dict(masks="D0",mechanical="D3",stop="D0",entrance="D1",exit="D1",image="D0",
                      detector="D3",travel="D3",sampling="D0",angles="D1",beam="D1",spectrum="D3",
                      settings="D0",ambient="D0",measured_environment="D3",glass="D0",thermal="D3",
                      merit="D0",frequency="D3"))
