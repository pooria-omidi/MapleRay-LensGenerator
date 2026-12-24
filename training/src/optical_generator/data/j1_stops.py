"""Internal-stop diagnostic for a frozen J1 input. No target/result or data split is accepted here."""
from dataclasses import dataclass,replace
import math

import torch

from .unified.tensor import LINKS
from .unified.record import check,key
from .v3.queries import signatures
from ..models.encoding import TYPES


@dataclass(frozen=True)
class StopInAir:
    after_surface: int              # zero based, air following a glass exit
    fraction: float                # strictly inside the vertex interval


def first_order(side,location):
    """Recover stop position, clear radius and entrance-pupil plane using public d-line data."""
    i=location.after_surface
    ss=side["surfaces"]
    check(0<=i<len(ss)-1 and ss[i]["after"]==0 and ss[i+1]["after"] and 0<location.fraction<1,
          "stop must be in air")
    a,b,c,d=1.,0.,0.,1.
    n=1.
    for j,s in enumerate(ss[:i+1]):
        g=s["after"]
        m=side["materials"][g-1]["n"][1] if g else 1.
        phi=(m-n)*s["c_mm_inv"]
        c,d=c-a*phi,d-b*phi
        n=m
        u=s["interval_mm"]*(location.fraction if j==i else 1.)/n
        a,b=a+c*u,b+d*u
    check(abs(a)>1e-6 and n==1. and abs(a*d-b*c-1)<1e-7,"singular internal pupil")
    ep=side["entrance"]["diameter_mm"]
    z=ss[i]["z_mm"]+ss[i]["interval_mm"]*location.fraction
    r=abs(a)*ep/2
    for j,sign in [(i,1),(i+1,-1)]:
        f=ss[j]
        h=min(r,side["masks"][j]["clear_mm"])
        k=f["c_mm_inv"]
        check(f["type"]=="sphere" and abs(k*h)<1 and f["a4_mm_inv3"]==0,"non spherical host")
        sag=k*h*h/(1+math.sqrt(1-(k*h)**2))
        check(sign*(z-f["z_mm"])-max(0.,sign*sag)>=.01-1.e-10,"clearance to stop")
    return dict(z_mm=z,radius_mm=r,ep_z_mm=b/a,ep_diameter_mm=ep)


def internal_stop_view(batch,views,locations):
    """Rebind a strictly public fixed-image T3 batch to physical stop locations.

    Same F/d/C angular field grid and normalized pupil coordinates. The ray solver now
    aims at the physical iris. BEAM widths refer to the incident entrance pupil.
    """
    check(batch.channel=="T3.rms_um" and len(views)==len(locations)==len(batch.fields.keys),
          "RMS batch only")
    f=batch.fields
    check(f.kind.device.type=="cpu","bind before transferring to GPU")
    values=f.values.clone()
    relation=f.relations.clone()
    node=batch.physics.node.clone()
    code=20+2*LINKS.index("stop_face")
    keys=[]
    physical=[]
    for i,(v,loc) in enumerate(zip(views,locations,strict=True)):
        check(type(loc)==StopInAir and v["channel"]==batch.channel and len(v["sides"])==1,
              "location schema")
        side=v["sides"][0]
        check(f.keys[i]==key(["U2.1",batch.channel,side,v["query"]]) and
              side["stop"]["position"]=="front" and side["sampling"]["aiming"]=="front_stop_direct",
              "public binding")
        param=first_order(side,loc)
        physical.append(param)
        def rows(kind):
            return f.kind[i].eq(TYPES.index(kind)).nonzero().flatten().tolist()
        stop,=rows("STOP")
        pupil,=rows("PUPIL")
        beam,=rows("BEAM")
        faces=rows("SURFACE")
        before,host=faces[0],faces[loc.after_surface]
        check(relation[i,stop,before].item()==code and not relation[i,stop,host] and
              not relation[i,host,stop],"stop host")
        relation[i,stop,before]=relation[i,before,stop]=0
        relation[i,stop,host],relation[i,host,stop]=code,code+1
        z,r=param["z_mm"]/100,param["radius_mm"]/100
        values[i,stop,:3]=torch.tensor([z,r,r])
        values[i,pupil,0]=param["ep_z_mm"]/100
        # The incoming beam diameter does not change just because the iris radius changes.
        check(torch.allclose(values[i,beam,2:4]*2,values[i,pupil,1]),"incident pupil")
        for surf,face in zip(side["surfaces"],faces,strict=True):
            check(node[i,face,10].item()==1,"missing stop distance")
            node[i,face,4]=surf["z_mm"]/100-z
        keys.append(key(["U2.stop_diagnostic.1",f.keys[i],"internal_real_aim",
                         loc.after_surface,loc.fraction,param]))
    keys=tuple(keys)
    query=replace(batch.query,binding=keys)
    fields=replace(f,keys=keys,relations=relation,values=values)
    return replace(batch,fields=fields,physics=replace(batch.physics,node=node),
                   query=query,signature=signatures(query)),physical
