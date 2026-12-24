"""J1 only. Verify one-case files, generate blinded views and construct loss targets separately."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from .unified.compiler import PermissionCompiler
from .unified.legacy import ROOT, digest
from .unified.masks import label_mask
from .unified.record import UnifiedOpticalRecord, check

DEST = ROOT/"dataset/phase1/u3_j1_20261223"
CHANNELS = dict(gap="T1.gap_before",next="T2.next",efl="T3.efl_mm",rms="T3.rms_um")
NAMES = tuple(CHANNELS)
LAYOUT = "j1.inputs.v1"


def read(path):
    return json.loads(path.read_bytes())


@dataclass(frozen=True)
class Recipe:
    task: str
    position: int


def recipes(state):
    pieces = state.structure["element_faces"]
    for k,(start,end) in enumerate(pieces):
        if k and not state.prescription["surfaces"][start-1]["after"]:
            yield Recipe("gap",k)
        # At eight pieces END is forced by the public problem definition.
        if k+1<8:
            yield Recipe("next",k+1)
    yield Recipe("efl",0)
    yield Recipe("rms",0)


def inputs(state,recipe,compiler):
    """Sole path from one physical state to visible model conditions, independent of labels."""
    public = compiler.compile(CHANNELS[recipe.task],[state],dict(position=recipe.position))
    if recipe.task=="gap":
        # EFL plus one unknown air gap is nearly an analytic inverse. This
        # ablation intentionally withholds the spec, including target EFL.
        public["sides"][0].pop("design")
    return public


def answer(record,recipe):
    state = record.states[0]
    k = recipe.position
    if recipe.task=="gap":
        start = state.structure["element_faces"][k][0]
        rear = state.prescription["surfaces"][start-1]
        check(rear["after"]==0 and rear["interval_mm"]>0,"gap ownership")
        return [rear["interval_mm"]/state.design["efl_mm"]]
    if recipe.task=="next":
        pieces=state.structure["element_faces"]
        return [2 if k==len(pieces) else int(pieces[k][0]==pieces[k-1][1])]
    m=record.measurements[0]
    return [m["efl_mm"]] if recipe.task=="efl" else m["rms_um"]


def supervision(record,recipe,view):
    target = np.array(answer(record,recipe),dtype=np.float64)
    valid = label_mask(view,target)
    check(valid.all(),"J1 requires complete targets")
    return target,valid


class Cases:
    def __init__(self,root=DEST):
        self.root=Path(root)
        self.manifest=read(self.root/"manifest.json")
        self.hash=digest(self.root/"manifest.json")
        files=self.manifest["files"]
        for name in ("dataset.yaml","quality.json"):
            check(digest(self.root/name)==files[name],"dataset binding")
        self.config=read(self.root/"dataset.yaml")
        self.quality=read(self.root/"quality.json")
        check(self.manifest["schema"]==self.config["schema"]=="optical.j1.v1" and
              self.manifest["release"]==self.config["release"]=="local_j1" and
              self.config["tasks"]==list(CHANNELS.values()) and self.quality["status"]=="pass" and
              self.quality["split_overlap"]==0,"J1 release")
        self.paths={}
        for part in ("train","valid"):
            check(self.config[part]==part,"partition directory")
            names=sorted(name for name in files if name.startswith(part+"/"))
            actual=sorted(p.relative_to(self.root).as_posix() for p in (self.root/part).glob("*.json"))
            check(names==actual and len(names)==self.config["samples"][part]>0,"case census")
            self.paths[part]=names

    def get(self,part,i):
        path=self.paths[part][i]
        file=self.root/path
        check(digest(file)==self.manifest["files"][path],"case digest "+path)
        rec=UnifiedOpticalRecord.from_dict(read(file))
        p=rec.provenance
        check(p["release"]=="local_j1" and p["case_id"]==file.stem and
              p["split"]==("train" if part=="train" else "validation"),"split")
        return rec

    def verify(self,raw=True):
        used=set()
        totals={}
        for part,paths in self.paths.items():
            ids=set()
            counts=Counter()
            for i in range(len(paths)):
                rec=self.get(part,i)
                p=rec.provenance
                check(not ids.intersection({(k,p[k]) for k in ("family","physical_key","attempt_id","source_key")}),
                      "repeated family")
                ids.update((k,p[k]) for k in ("family","physical_key","attempt_id","source_key","batch_group"))
                if raw:
                    m=rec.measurements[0]
                    folder=(ROOT/m["labels_ref"]).parent
                    check(folder.resolve().is_relative_to((ROOT/"outputs").resolve()),"measurement folder")
                    for name in ("image.bin","readback.tsv","lens.zmx"):
                        check(digest(folder/name)==p["hashes"][name],"changed measurement")
                for r in recipes(rec.states[0]):
                    counts[r.task]+=1
            check(not used.intersection(ids),"train/valid overlap")
            used.update(ids)
            expected=self.quality["splits"][part]
            check(counts==dict(gap=expected["T1"],next=sum(expected["T2"].values()),
                               efl=len(paths),rms=len(paths)),"target count mismatch")
            totals[part]=dict(counts)
        return totals
