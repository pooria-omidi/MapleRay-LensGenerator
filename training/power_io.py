"""POWER interchange writer. Excludes the original training/publishing workflows."""
import csv
import io
import json
import os
import time
import numpy as np

from optical_generator.data.form_learning import attributes, LABELS
from optical_generator.data.j1 import Recipe
from optical_generator.data.j1_iris import pack
from optical_generator.data.j1_cache import tensors, recipe_version
from optical_generator.data.lens_types import classify
from optical_generator.data.power_rules import groups, flags
from optical_generator.data.match_bank import SCHEMA, hashes, MatchedBank, compact
from optical_generator.data.match_rules import matches, EPS
from optical_generator.data.v3.queries import signatures
from optical_generator.data.unified.record import key, check
from optical_generator.data.unified.legacy import digest


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    if isinstance(data,bytes):
        temp.write_bytes(data)
    else:
        temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for i in range(10):
        try:
            os.replace(temp,path)
            break
        except PermissionError:
            if i==9:
                raise
            time.sleep(.05)


def grid():
    i=np.arange(128)
    phi=i*2.399963229728653+1.23
    r=np.sqrt((i+.5)/128)
    return dict(h=np.linspace(0.,1.,21).tolist(),xy=np.column_stack((r*np.cos(phi),r*np.sin(phi))).tolist())


def scaled(surfaces):
    # No absolute focal length, aperture, glass ID or stop. Even material substitutions share this key.
    length=surfaces[-1][0]-surfaces[0][0]
    check(length>0,"axial length")
    return [(round((z-surfaces[0][0])/length,5),round(c*length,5),int(bool(g))) for z,c,r,g in surfaces]


def save(base,part,slug,rows,table):
    view=pack([(r,Recipe("rms",0)) for r in rows],pad_to=90,table=table)
    data=tensors(view)
    check(all(np.isfinite(v).all() for v in data.values()) and signatures(view.query)==view.signature,"tensor contents")
    files={}
    for row,tag,query,h in zip(rows,view.fields.keys,view.signature,hashes(data),strict=True):
        row["metadata"].update(binding=tag,query=query,tensor_sha256=h)
        p=base/part/(row["id"]+".json")
        atomic(p,row)
        files[row["id"]]=digest(p)
    dest=base/"cache"/(slug+".npz")
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**data,parent=np.array([x["id"] for x in rows],dtype="S64"),
                 bindings=np.asarray(view.fields.keys,dtype="S64"),queries=np.asarray(view.signature,dtype="S64"))
    os.replace(tmp,dest)
    return dict(file=dest.name,digest=digest(dest),n=len(rows),part=part,files=files)


def paired_csv(rows,dest):
    output=io.StringIO(newline="")
    w=csv.writer(output,lineterminator="\n")
    w.writerow(["cell","a","b","actual_a_minus_b_um","power_order","joint_layout","material","stop","same_sign_counts","same_type42","all_four","clear"])
    items=matches(rows,False)
    for i,j,cell,dy,p,c,m,s,order,same in items:
        w.writerow([cell,rows[i]["id"],rows[j]["id"],dy,int(p),int(c),int(m),int(s),int(order),int(same),int(p and c and m and s),int(abs(dy)>EPS)])
    atomic(dest,output.getvalue().encode("utf-8-sig"))
    return digest(dest)
