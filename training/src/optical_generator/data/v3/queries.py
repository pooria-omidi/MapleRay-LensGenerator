"""Public 2b queries. Their identity never enters the network as a numeric input."""
from hashlib import sha256
import math

import torch

from ...contracts.small_v3 import QueryBatch, require
from ...models.encoding import TYPES


def signatures(query):
    keys = []
    for i, visible in enumerate(query.binding):
        h = sha256(repr((visible, query.task_id)).encode())
        if query.partners:
            require(len(query.partners)==len(query.binding),"BINDING_MISMATCH","peer count")
            h.update(query.partners[i].encode())
        for field in (query.owner,query.channel,query.valid,query.launch,query.ray_ids,query.condition):
            if field is not None:
                t = field[i].contiguous()
                h.update(repr((tuple(t.shape),str(t.dtype))).encode())
                h.update(t.numpy().tobytes())
        keys.append(h.hexdigest())
    return tuple(keys)


def public_query(row, f, req):
    code = "TARGET_NOT_APPLICABLE"
    if req.task_id == "T3":
        require(not req.surface and not req.launches,code,"T3.extra")
        if req.channel == "efl_mm":
            require(req.strict_scale and not req.fields, "VISIBILITY_VIOLATION","T3.efl")
            channels = [0]
        else:
            require(req.channel == "rms_um" and req.fields and
                    all(type(j) is int and 0 <= j < 21 for j in req.fields)
                    and len(set(req.fields))==len(req.fields),code,"T3.fields")
            channels = [j+1 for j in req.fields]
        owner = torch.zeros((1,len(channels)),dtype=torch.long)
        return QueryBatch("T3",owner,torch.tensor([channels]),owner.eq(0),f.keys)

    indices = (f.kind[0]==TYPES.index("SURFACE")).nonzero().flatten()
    require(req.task_id=="T7" and req.channel=="hit_xyz" and not req.fields
            and type(req.surface) is int and 1 <= req.surface <= len(indices)
            and 0<len(req.launches)<=2688 and not req.strict_scale,code,"T7.surface")
    stop = row["final"]["stop"]
    spec = row["spec"]
    require(stop["position"]=="front" and spec["conjugate"]=="infinity"
            and stop["r"]>0 and spec.get("ambient",1)==1,code,"T7.launch_domain")
    launch = torch.zeros(1,len(req.launches),80)
    ids = []
    for i,(ray,field,px,py) in enumerate(req.launches):
        require(type(ray) is int and ray>=0 and 0<=field<=1 and px*px+py*py<=1.000001,
                code,"T7.pupil")
        ids.append(ray)
        theta = math.radians(field*spec["halfField"])
        # Query 16+16, event 24+24. Launch is reconstructed from STOP and
        # prescribed pupil sampling, without opening the ray event archive.
        context = [field,theta,px,py,.5875618,req.surface/16,stop["r"]/100,1.]
        event = [px*stop["r"]/100,py*stop["r"]/100,stop["z"]/100,
                 0.,math.sin(theta),math.cos(theta),1.,.5875618]
        launch[0,i,:8] = torch.tensor(context)
        launch[0,i,16:24] = 1.
        launch[0,i,32:40] = torch.tensor(event)
        launch[0,i,56:64] = 1.
    require(len(set(ids))==len(ids) and torch.isfinite(launch).all(),code,"T7.launch_order")
    owner = torch.full((1,len(ids)),int(indices[req.surface-1]),dtype=torch.long)
    return QueryBatch("T7",owner,torch.full_like(owner,req.surface),owner.ge(0),f.keys,
                      launch,torch.tensor([ids]))


def combine_queries(views, bindings):
    queries = [v.queries for v in views]
    first = queries[0]
    for v,q in zip(views,queries):
        require(q.owner.shape==q.channel.shape==q.valid.shape==first.owner.shape
                and signatures(q)==v.inputs.query_keys, "BINDING_MISMATCH","queries")
        if q.task_id == "T3":
            require(torch.equal(q.channel,first.channel),"BINDING_MISMATCH","T3.quantity")
        if v.targets is not None:
            require(v.targets.query_keys==v.inputs.query_keys,"BINDING_MISMATCH","targets")
    def join(name):
        return None if getattr(first,name) is None else torch.cat([getattr(q,name) for q in queries])
    partners = ()
    if first.task_id in ("T6","T8"):
        require(len(queries)%2==0 and all(q.partners==(bindings[i^1],)
                for i,q in enumerate(queries)), "BINDING_MISMATCH","paired views")
        partners = tuple(q.partners[0] for q in queries)
    return QueryBatch(first.task_id,join("owner"),join("channel"),join("valid"),
                      bindings,join("launch"),join("ray_ids"),join("condition"),partners)
