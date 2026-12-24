"""OpticalSmall-v3 MATCH reads the same inputs and supervision as TYPE. Optics are never serialized as labels."""
from pathlib import Path
import hashlib

import numpy as np
import torch

from .form_learning import scale_spec, WIDTH
from .unified.record import key, check
from .unified.legacy import digest
from .j1 import read
from .j1_cache import recipe_version
from .match_rules import SCHEMA



def hashes(data):
    for i in range(len(next(iter(data.values())))):
        h=hashlib.sha256()
        for k in sorted(data):
            h.update(data[k][i].tobytes())
        yield h.hexdigest()


def compact(raw):
    # Only the three nominal conditions and 42 type bits enter the conditional model.
    # The recognizer has a separately permission-compiled optical input.
    entry=dict(raw["metadata"])
    entry["measured"]={k:raw["measurement"][k] for k in ("rms_um","worst_um","rays","engine")}
    return entry


class MatchedBank:
    def __init__(self,part,device,folder):
        check(part in ("train","valid"),"unknown partition")
        self.part=part
        self.device=device
        folder=Path(folder)
        self.manifest=read(folder/"manifest.json")
        d=self.manifest
        check(d["config"]==digest(folder/"dataset.yaml") and d["quality"]==digest(folder/"quality.json")
              and d["schema"]==SCHEMA and d["recipe"]==recipe_version(),"dataset header")
        collection=d["parts"][part]
        expected=collection["files"]
        check(set(expected)=={p.stem for p in (folder/part).glob("*.json")} and
              len(expected)==collection["count"]>0,"unexpected files")
        self.keys=[]
        self.queries=[]
        self.rows=[]
        self.storage={}
        start=0
        for item in collection["shards"]:
            p=folder/"cache"/item["file"]
            check(digest(p)==item["digest"],"changed data shard")
            with np.load(p,allow_pickle=False) as arr:
                names=arr["parent"].astype(str).tolist()
                keys=arr["bindings"].astype(str).tolist()
                signatures=arr["queries"].astype(str).tolist()
                data={k:arr[k] for k in arr.files if k not in ("parent","queries","bindings")}
            n=len(names)
            check(n==item["n"] and (not self.storage or set(data)==set(self.storage)),"cache schema")
            for k,a in data.items():
                x=torch.from_numpy(a)
                if not start:
                    self.storage[k]=torch.empty((len(expected),*x.shape[1:]),dtype=x.dtype,device=device)
                self.storage[k][start:start+n].copy_(x)
            for uid,tag,sig,fp in zip(names,keys,signatures,hashes(data),strict=True):
                file=folder/part/(uid+".json")
                check(digest(file)==expected[uid],"changed optical data")
                raw=read(file)
                row=compact(raw)
                check(row["id"]==uid==raw["id"] and row["split"]==part==raw["provenance"]["split"] and
                      row["physical"]==key(raw["prescription"]) and row["tensor_sha256"]==fp and
                      (tag,sig)==(row["binding"],row["query"]),"row alignment")
                self.rows.append(row)
            self.keys.extend(keys)
            self.queries.extend(signatures)
            start+=n
        self.ids=np.array([r["id"] for r in self.rows])
        self.groups=np.array([r["family"] for r in self.rows])
        self.features=np.array([r["type"]["bits"] for r in self.rows])
        self.t=torch.tensor(self.features,dtype=torch.float32,device=device)
        self.s=torch.tensor([scale_spec(r["conditions"]) for r in self.rows],dtype=torch.float32,device=device)
        self.y=torch.tensor([r["measured"]["rms_um"] for r in self.rows],dtype=torch.float32,device=device)
        check(start==len(expected)==len(set(self.ids))==len(set(self.keys)) and self.y.shape==(start,21) and
              self.t.shape==(start,WIDTH) and (self.y>0).all() and (self.y<=25).all(),"data count or range")
