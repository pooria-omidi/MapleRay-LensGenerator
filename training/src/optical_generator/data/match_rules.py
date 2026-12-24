"""Pure specimen and comparison rules. Pair membership never uses a predicted score."""
from collections import Counter, defaultdict
from itertools import combinations

from .unified.record import check

SCHEMA = "optical.matched.1"
EPS = .10
TIE = 1.e-4


def identity(r):
    return (*r["conditions"],r["type"]["elements"],r["type"]["groups"])


def difference(a,b):
    check(identity(a)==identity(b) and a["family"]==b["family"],"incomparable specimens")
    x,y=a["type"],b["type"]
    p=x["powers"]!=y["powers"]
    c=x["layout"]!=y["layout"]
    # Reordering the same multiset of glasses alone does not count as a material change.
    mat=sorted(a["materials"])!=sorted(b["materials"]) and any(
        abs(u[0]-v[0])>=.01 or abs(u[1]-v[1])>=3.
        for u,v in zip(a["nd_vd"],b["nd_vd"],strict=True))
    s=a["stop_after"]!=b["stop_after"]
    return p,c,mat,s


def grouped(rows):
    group=defaultdict(list)
    for i,r in enumerate(rows):
        group[r["family"]].append(i)
    return group


def matches(rows,clear_only=True):
    result=[]
    for group,ids in grouped(rows).items():
        for i,j in combinations(ids,2):
            a,b=rows[i],rows[j]
            p,c,m,s=difference(a,b)
            dy=a["measured"]["worst_um"]-b["measured"]["worst_um"]
            if clear_only and abs(dy)<=EPS:
                continue
            perm=p and a["type"]["powers"].count("+")==b["type"]["powers"].count("+")
            result.append((i,j,group,dy,p,c,m,s,perm, a["type"]["bits"]==b["type"]["bits"]))
    return result


def census(rows):
    by=grouped(rows)
    check(rows and len(by)==len(set(map(identity,rows))) and
          len({tuple(q["conditions"]) for q in rows})==len(by),"not one exact condition per source")
    pairs=matches(rows,False)
    clear=[p for p in pairs if abs(p[3])>EPS]
    strict=[p for p in clear if all(p[4:8])]
    same=[p for p in clear if p[-1]]
    ordered=[p for p in strict if p[8]]
    def count(items):
        return len({r[2] for r in items})
    def hist(seq):
        return dict(sorted(Counter(map(str,seq)).items()))
    def quant(seq):
        data=sorted(seq)
        return [data[round(x*(len(data)-1))] for x in [0,.1,.5,.9,1]] if data else []
    dimensions=("powers","layout","materials","stop_after")
    per={d:[] for d in dimensions}
    cases=[]
    for group,ids in by.items():
        batch=[rows[i] for i in ids]
        keys=[(q["type"]["powers"],q["type"]["layout"],tuple(q["materials"]),q["stop_after"]) for q in batch]
        for k,values in zip(dimensions,zip(*keys),strict=True):
            per[k].append(len(set(values)))
        cases.append(len(ids))
    sig=[r["type"]["powers"] for r in rows]
    return dict(n=len(rows),cells=len(by),layouts=len({r["type"]["layout"] for r in rows}),
        types=len({tuple(r["type"]["bits"]) for r in rows}),orders=len(set(sig)),
        glasses=len({g for r in rows for g in r["materials"]}),
        material_sequences=len({tuple(q["materials"]) for q in rows}),sizes=quant(cases),
        all_pairs=len(pairs),clear_pairs=len(clear),strict_pairs=len(strict),strict_cells=count(strict),
        strict_raw=sum(all(r[4:8]) for r in pairs),permuted_pairs=len(ordered),permuted_cells=count(ordered),
        same_bits_pairs=len(same),same_bits_cells=count(same),pair_delta_um=quant(abs(p[3]) for p in strict),
        pair_changes={k:sum(q[4+i] for q in clear) for i,k in enumerate(dimensions)},
        within_cell={k:quant(v) for k,v in per.items()},
        pieces=hist(q["type"]["elements"] for q in rows),stops=hist(q["stop_after"] for q in rows),
        ng=hist("%d/%d"%identity(q)[-2:] for q in rows),
        sites=len({q["stop_after"] for q in rows}),two_bonds=sum(q["type"]["elements"]-q["type"]["groups"]==2 for q in rows),
        internal=sum(q["stop_after"]>0 for q in rows),by_name=hist(v for r in rows for v in r["type"]["candidates"]),
        fno=hist(q["conditions"][1] for q in rows),half=hist(q["conditions"][2] for q in rows),
        focal=quant(q["conditions"][0] for q in rows),power_order=hist(sig),by_layout=hist(q["type"]["layout"] for q in rows),
        worst_um=quant(q["measured"]["worst_um"] for q in rows),
        pass15=sum(q["measured"]["worst_um"]<=15 for q in rows))
