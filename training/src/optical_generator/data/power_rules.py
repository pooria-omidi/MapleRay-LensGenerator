"""Offline POWER strata. The exact group matrix and labels must never be features for recognition."""
from .lens_types import classify, require


def groups(lens,slot):
    surfaces = lens["surfaces"]
    rows = [(s["z"],s["c"],s["r"],s["after"]) for s in surfaces]
    typ = classify(rows,lens["glass"],lens["image"],slot)
    result = []
    for index,g in enumerate(typ["components"]):
        i,j = g["faces"]
        c = (rows[i][1]-rows[j][1])*typ["efl_mm"]
        phi = g["power"]*typ["efl_mm"]
        result.append(dict(group=index+1,size=g["size"],phi_f=phi,delta_c_f=c,
                    positive=phi>0,weak=abs(phi)<.10,contrary=phi*c<0,
                    bonded=g["size"]>=2,triple=g["size"]>=3))
    require("".join("+" if r["positive"] else "-" for r in result)==typ["powers"],"zero group")
    return result


def flags(records):
    weak=[x for x in records if x["weak"]]
    contrary=[x for x in records if x["contrary"]]
    triple=any(x["triple"] for x in records)
    multi=sum(x["bonded"] for x in records)>=2
    return dict(weak=bool(weak),contrary=bool(contrary),triple=triple,multi=multi,
                triple_plus=triple and multi,complex=triple or multi,
                strong_contrary=any(not x["weak"] for x in contrary),
                weak_positive=any(x["positive"] for x in weak),
                weak_negative=any(not x["positive"] for x in weak),
                contrary_positive=any(x["positive"] for x in contrary),
                contrary_negative=any(not x["positive"] for x in contrary))
