"""Bound, reconstructible dense J1 cache. Keep provenance and supervision off the encoder path."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn.functional as F

from ..contracts.small_v3 import PhysicsBatch, QueryBatch
from ..models.encoding import FieldBatch
from .j1 import CHANNELS, NAMES, LAYOUT, read
from .unified.compiler import APPROVED, PermissionCompiler
from .unified.record import check,key
from .unified.legacy import ROOT, digest
from .unified.tensor import U2Batch, Tables, pack_views
from .v3.queries import signatures
from .j1 import inputs,recipes,supervision

MAX_N = dict(gap=41,next=36,efl=42,rms=90)
FILES = ("data/j1.py","data/j1_cache.py","data/unified/tensor.py","data/unified/compiler.py",
         "data/unified/masks.py","data/unified/record.py","data/v3/physics.py",
         "optics/visible_chain.py","optics/paraxial.py","models/encoding.py","data/v3/queries.py")


def recipe_version():
    return key([LAYOUT,APPROVED,[(name,digest(ROOT/"src/optical_generator"/name)) for name in FILES]])


def tensors(batch):
    """Trim all-zero trailing geometric pairs, keeping physical token edges intact."""
    f,p,a,q=batch.fields,batch.physics,batch.tables,batch.query
    g=min(42,f.kind.shape[1])
    check(not any(torch.any(t[:,g:]) or torch.any(t[:,:,g:]) for t in (p.pair,p.topology)),
          "unsafe geometric trim")
    check(not torch.any(f.values[f.state==3]) and torch.isfinite(f.values).all(),"invalid values")
    values = dict(kind=f.kind.byte(),role=f.role.byte(),state=f.state.byte(),position=f.position,
                  values=f.values,relations=f.relations.byte(),node=p.node,local=p.local,
                  pair=p.pair[:,:g,:g],topology=p.topology[:,:g,:g].byte(),
                  spectrum=F.pad(p.spectrum,(0,0,0,0,0,8-p.spectrum.size(1))),
                  material=p.material.byte(),group=a.group.byte(),field_wave_weight=a.field_wave_weight,
                  valid=a.valid,field_owner=a.field_owner.short(),wave_owner=a.wave_owner.short(),
                  pupil_xy=a.pupil_xy,pupil_valid=a.pupil_valid,beam_owner=a.beam_owner.short(),
                  owner=q.owner.short(),channel=q.channel.short())
    if q.condition is not None:
        values["condition"]=q.condition
    # Only full public attention and complete queries occur in J1.
    check(torch.equal(f.visible,f.valid[:,:,None]&f.valid[:,None,:]) and q.valid.all() and
          p.strict_scale and not q.partners and q.launch is None,"unhandled cache semantics")
    return {k:v.contiguous().numpy() for k,v in values.items()}


def write_shard(dest,part,task,number,items):
    cases,views,ys,masks=zip(*items)
    packed=pack_views(list(views),pad_to=MAX_N[task])
    data=tensors(packed)
    owners=np.array(cases,dtype=np.int32)
    keys=np.asarray(packed.fields.keys,dtype="S64")
    queries=np.asarray(packed.signature,dtype="S64")
    stem=f"{part}_{task}_{number:04}"
    a,b=dest/(stem+".npz"),dest/(stem+"_labels.npz")
    np.savez(a,**data,bindings=keys,queries=queries)
    np.savez(b,y=np.stack(ys),valid=np.stack(masks),queries=queries,recipe=owners)
    return dict(n=len(items),name=a.name,sha256=digest(a),labels=b.name,labels_sha256=digest(b))


def build_block(job):
    from .j1 import Cases
    torch.set_num_threads(1)
    root,dest,part,first,last=job
    ds=Cases(root)
    compiler=PermissionCompiler()
    by_task=defaultdict(list)
    for idx in range(first,last):
        rec=ds.get(part,idx)
        for r in recipes(rec.states[0]):
            view=inputs(rec.states[0],r,compiler)
            y,mask=supervision(rec,r,view)
            by_task[r.task].append(((idx,r.position),view,y,mask))
    return {t:write_shard(dest,part,t,first,by_task[t]) for t in NAMES}


def bind(task,arrays,keys,queries):
    """Restore only public tensors; no answer, ID, split, class weight or result mask."""
    v=arrays
    kind=v["kind"].long()
    valid=kind.ne(0)
    t=CHANNELS[task].split(".")[0]
    f=FieldBatch(t,kind,v["role"].long(),v["values"],v["state"].long(),v["position"],
                 v["relations"].long(),valid[:,:,None]&valid[:,None,:],keys)
    n=kind.size(1)
    extra=n-v["pair"].size(1)
    def square(x):
        return F.pad(x,(0,0,0,extra,0,extra)) if extra else x
    p=PhysicsBatch(v["node"],square(v["pair"]),square(v["topology"].long()),v["local"],
                   v["spectrum"],v["material"].long(),True)
    a=Tables(v["group"].long(),v["field_wave_weight"],v["valid"],v["field_owner"].long(),
             v["wave_owner"].long(),v["pupil_xy"],v["pupil_valid"],v["beam_owner"].long())
    q=QueryBatch(t,v["owner"].long(),v["channel"].long(),torch.ones_like(v["owner"],dtype=torch.bool),
                 keys,condition=v.get("condition"))
    return U2Batch(f,p,a,q,CHANNELS[task],queries)


class Bank:
    """Pinned immutable indices on CPU, compact numerical arrays on the selected device."""
    def __init__(self,ds,part,task,device,*,cache=None):
        path=Path(cache or ds.root/"cache")
        meta=read(path/"manifest.json")
        check(meta["dataset"]==ds.hash and meta["version"]==recipe_version(),"stale cache")
        count=meta["counts"][part][task]
        self.task,self.device=task,device
        self.bindings,self.signatures=[],[]
        self.storage={}
        targets,indices=[],[]
        i=0
        for entry in meta["parts"][part][task]:
            a,b=path/entry["name"],path/entry["labels"]
            check(digest(a)==entry["sha256"] and digest(b)==entry["labels_sha256"],"cache checksum")
            j=i+entry["n"]
            with np.load(a,allow_pickle=False) as raw,np.load(b,allow_pickle=False) as labels:
                check(np.array_equal(raw["queries"],labels["queries"]),"cache target order")
                keys=tuple(raw["bindings"].astype(str).tolist())
                sigs=tuple(raw["queries"].astype(str).tolist())
                self.bindings.extend(keys)
                self.signatures.extend(sigs)
                data={k:torch.from_numpy(raw[k]) for k in raw.files if k not in ("queries","bindings")}
                restored=bind(task,data,keys,sigs)
                check(signatures(restored.query)==sigs and len(sigs)==j-i,"cache query signatures")
                for name,x in data.items():
                    if not i:
                        self.storage[name]=torch.empty((count,*x.shape[1:]),dtype=x.dtype,device=device)
                    self.storage[name][i:j].copy_(x,non_blocking=True)
                targets.append((labels["y"],labels["valid"]))
                indices.append(labels["recipe"])
            i=j
        check(count==i and count>0,"cache rows")
        self.y=np.concatenate([p[0] for p in targets])
        self.mask=np.concatenate([p[1] for p in targets])
        self.recipe=np.concatenate(indices)
        check(self.mask.shape==self.y.shape and self.mask.all() and np.isfinite(self.y).all(),"targets")
        self.value=torch.as_tensor(self.y,dtype=torch.float32,device=device)
        self.valid=torch.as_tensor(self.mask,device=device)

    def __len__(self):
        return len(self.bindings)

    def batch(self,ids):
        ids=np.asarray(ids,dtype=np.int64)
        index=torch.as_tensor(ids,device=self.device)
        x={k:t.index_select(0,index) for k,t in self.storage.items()}
        public=bind(self.task,x,tuple(self.bindings[j] for j in ids),tuple(self.signatures[j] for j in ids))
        return public,self.value.index_select(0,index),self.valid.index_select(0,index)
