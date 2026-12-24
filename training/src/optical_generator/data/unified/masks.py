"""Supervision only. Unknown status, a known miss and a true zero are distinct."""
import numpy as np
from .compiler import complete_aperture, complete_image
from .record import check


def arrival_history(status):
    """Input [face,ray], 1 hit, 0 first failure, NaN unknown. Never resurrect."""
    s = np.asarray(status,dtype=float)
    check(s.ndim==2 and np.all((s==0)|(s==1)|np.isnan(s)),"ray statuses")
    result = np.empty_like(s)
    alive = np.ones(s.shape[1])
    for i,row in enumerate(s):
        alive = np.where(alive==1,row,alive)
        result[i] = alive
    return result


def label_mask(view, y):
    channel = view["channel"]
    t = channel.split(".")[0]
    sides = view["sides"]
    y = np.asarray(y,dtype=float)
    valid = np.isfinite(y)
    shape = {"T1":(1,), "T2":(1,), "T3":(1,), "T4":(3,), "T5":(3,),
             "T6":(3,), "T8":(1,), "T9":(4,)}.get(t)
    if channel=="T3.rms_um":
        shape = (len(sides[0]["sampling"]["fields"]),)
    if t=="T7":
        grid = sides[0]["sampling"]
        shape = (len(grid["fields"])*len(grid["pupil_xy"]),4)
    check(y.shape==shape,"label dimensions")
    if t in ("T4","T5","T9"):
        flag = {"T4":2,"T5":1,"T9":0}[t]
        check(not valid[flag] or y[flag] in (0,1),"status")
        if not valid[flag] or y[flag]!=1:
            valid[np.arange(y.size)!=flag] = False
        if t!="T5" and not complete_aperture(sides[0]):
            valid[flag] = False
    elif t=="T6":
        valid[2] &= all(complete_image(side) for side in sides)
    elif t=="T7":
        check(np.all(~valid[:,3] | np.isin(y[:,3],[0,1])),"arrival")
        valid[:,:3] &= (y[:,3:4]==1)
    elif t in ("T2","T8"):
        check(not valid[0] or y[0] in (0,1,2),"class")
    return valid
