"""2a: derive model inputs exclusively from allowed geometry and glass tables."""
import math

import torch

from ...contracts.small_v3 import PhysicsBatch, require
from ...models.encoding import TYPES
from ...optics.visible_chain import AIR, WAVES, Chain, dispersion

CATALOG = "e44b9d969f68f6a1026b993ac126a881c3654d38f502ddf71ed09b18403408d2"
RELATIONS = ("successor", "next_element", "air_pair", "cemented_pair",
             "same_group", "same_glass", "glass_interval", "air_interval",
             "glass_at_face", "first_after_stop")
# Forward and inverse IDs are adjacent. Direct legacy edges are not re-added.
CAPACITY = 4
REFERENCE_MM = 100.


def pack(values):
    return [0. if x is None else x for x in values] + [float(x is not None) for x in values]


def spectral_table(row):
    waves = row.get("waves_nm", [])
    glass = row["final"]["glass"]
    result = {}
    for key, m in enumerate(glass, 1):
        raw = m.get("n")
        if raw is None:
            result[key] = (None, m["nd"], None)
            continue
        require(row.get("catalog_sha256") == CATALOG, "SOURCE_MISMATCH", "catalog_sha256")
        require(len(waves) == len(raw) == 3 and set(waves) == set(WAVES),
                "SOURCE_MISMATCH", "waves_nm")
        ns = tuple(raw[waves.index(w)] for w in WAVES)
        require(all(math.isfinite(n) and n > 1 for n in ns)
                and abs(ns[1]-m["nd"]) <= 1e-5 and ns[0] > ns[1] > ns[2],
                "SOURCE_MISMATCH", "glass.n")
        result[key] = ns
    return result


def chain_for(row, cut):
    surfaces = row["final"]["surfaces"]
    table = spectral_table(row)
    after = [s["after"] for s in surfaces]
    intervals = tuple(None if i == cut else b["z"]-a["z"]
                      for i, (a,b) in enumerate(zip(surfaces, surfaces[1:])))
    return Chain(tuple(s["c"] for s in surfaces),
                 tuple(table[k] if k else AIR for k in after), intervals)


def physical_view(row, lens, f, request):
    """Surface order is physical. A token index is never a surface index."""
    def tokens(name):
        return (f.kind[0] == TYPES.index(name)).nonzero().flatten().tolist()

    ss, ee, mm, gg = map(tokens, ("SURFACE","ELEMENT","MATERIAL","GAP"))
    snap = row["final"]
    after = [s["after"] for s in snap["surfaces"]]
    pieces = [i for i, k in enumerate(after) if k]
    require(len(ss) == len(after) and len(ee) == len(mm) == len(pieces)
            and len(gg) == after[:-1].count(0), "BINDING_MISMATCH", "surface order")
    cut = pieces[request.element_index]-1 if request.task_id == "T1" else None
    chain = chain_for(row, cut)
    scale = REFERENCE_MM if request.strict_scale else row["spec"]["efl"]
    front = snap.get("stop", {})
    stop = None
    if front.get("position") == "front" and not request.strict_scale:
        stop = front["z"]-snap["surfaces"][0]["z"]
    # Neither image solve nor derived total length is available to masked views.
    image = None if request.mode == "pretrain" else snap["image"]-snap["surfaces"][0]["z"]
    n = f.kind.shape[1]
    node = torch.zeros(1,n,12)
    pair = torch.zeros(1,n,n,16)
    local = torch.zeros(1,n,24)
    topo = torch.zeros(1,n,n,CAPACITY,dtype=torch.long)
    use = torch.zeros(1,n,dtype=torch.long)
    indices = {}
    curves = []
    graph = {}

    def link(i, j, relation):
        code = 1 + 2*RELATIONS.index(relation)
        for a, b, k in ((i,j,code),(j,i,code+1)):
            if f.visible[0,a,b]:
                graph.setdefault((a,b),set()).add(k)

    # Object domains are closed intervals in surface sequence, anchored at left.
    domains = {token:(i,i) for i, token in enumerate(ss)}
    for i, token in enumerate(ss):
        if i:
            link(ss[i-1], token, "successor")
        phi = chain.power(i)
        local[0,token] = torch.tensor(pack([None if phi is None else phi*scale]+[None]*11))
    gaps = iter(gg)
    for i, k in enumerate(after[:-1]):
        if not k:
            token = next(gaps)
            domains[token] = (i,i+1)
            link(ss[i], ss[i+1], "air_interval")
            t = chain.lengths[i]
            if t is not None:
                local[0,token] = torch.tensor(pack([None,t/scale]+[None]*10))

    for j, (token, material, i) in enumerate(zip(ee, mm, pieces, strict=True)):
        domains[token] = domains[material] = (i,i+1)
        k = after[i]
        if k not in indices:
            curves.append([pack(v) for v in dispersion(chain.media[i])])
            indices[k] = len(curves)
        use[0,material] = indices[k]
        link(ss[i], ss[i+1], "glass_interval")
        link(material, ss[i], "glass_at_face")
        link(material, ss[i+1], "glass_at_face")
        if j:
            link(ee[j-1], token, "next_element")
            link(ee[j-1], token, "cemented_pair" if after[i-1] else "air_pair")
        for h in range(j):
            if lens.groups[h] == lens.groups[j]:
                link(ee[h], token, "same_group")
            if after[pieces[h]] == k:
                link(mm[h], material, "same_glass")
        abcd = chain.abcd(i, i+1)
        block = [None]*4
        if abcd is not None:
            a,b,c,d = abcd
            block = [a,b/scale,c*scale,d]
        local[0,token] = torch.tensor(pack([None,chain.lengths[i]/(scale*chain.media[i][1]),
                                            *block]+[None]*6))
    # The first SURFACE is a known anchor for a front stop, no extra global node.
    if stop is not None:
        link(tokens("SPEC")[0], ss[0], "first_after_stop")
    for (i,j), codes in graph.items():
        require(len(codes) <= CAPACITY, "CONFIG_INVALID", "relation capacity")
        topo[0,i,j,:len(codes)] = torch.tensor(sorted(codes))

    for token, (a,b) in domains.items():
        z = chain.path(0,a)
        span = chain.path(a,b)
        node[0,token] = torch.tensor(pack([
            a/16, None if z is None else math.asinh(z), None if z is None else z/scale,
            None if a == b or span is None else span/scale,
            None if z is None or stop is None else (z-stop)/scale,
            None if z is None or image is None else (image-z)/scale]))
        for peer, (u,v) in domains.items():
            if not f.visible[0,token,peer] or token == peer:
                continue
            ds = u-a
            dz = chain.path(a,u)
            extra = [None]*6
            if dz is not None:
                pf,pd,pc = [chain.path(a,u,w) for w in range(3)]
                sep = None
                if b>a and v>u and span is not None and chain.path(u,v) is not None:
                    sep = (chain.path(b,u) if b<u else chain.path(v,a) if v<a else 0.)/scale
                extra = [math.asinh(dz), dz/scale, abs(dz)/scale,
                         None if pd is None else (pd-dz)/scale,
                         None if pf is None or pc is None else (pf-pc)/scale, sep]
            pair[0,token,peer] = torch.tensor(pack([ds,abs(ds),*extra]))
    if request.task_id == "T3" and request.channel == "efl_mm":
        # Strict diagnostic excludes precomputed powers and transfer matrices.
        local.zero_()
    if request.task_id == "T2":
        # The material on the far side of the boundary is not known yet.
        local[0,ss[-1]].zero_()
        local[0,ee[-1],2:6] = 0.
        local[0,ee[-1],14:18] = 0.
    p = PhysicsBatch(node,pair,topo,local,torch.tensor([curves],dtype=torch.float32),
                     use,request.strict_scale)
    audit = dict(scale_mm=scale, strict=request.strict_scale, gap_cut_after_face=None if cut is None else cut+1,
                 surface_tokens=ss, element_tokens=ee, material_tokens=mm, gap_tokens=gg,
                 waves_nm=WAVES, catalog=row.get("catalog_sha256"), relation_names=RELATIONS,
                 blocked=["cross_gap_distance","cross_gap_opl","system_matrix","image_solve"]
                         if cut is not None else (["image_solve"] if request.mode=="pretrain" else []),
                 source="QGSO.final", unit="mm")
    if request.task_id == "T3" and request.channel == "efl_mm":
        audit["blocked"].extend(["spec.efl","paraxial_local","stop_position"])
    return p, audit


def combine_physics(views, n):
    rows = [v.inputs.physics for v in views]
    if rows[0] is None:
        require(all(p is None for p in rows), "BINDING_MISMATCH", "physics")
        return None
    require(all(p is not None and p.strict_scale == rows[0].strict_scale for p in rows),
            "BINDING_MISMATCH", "physics")
    m = max(p.spectrum.size(1) for p in rows)

    def stack(name, *lengths):
        ts = [getattr(p,name)[0] for p in rows]
        out = ts[0].new_zeros((len(rows),*lengths,*ts[0].shape[len(lengths):]))
        for i,t in enumerate(ts):
            if len(lengths) == 2:
                out[i,:t.size(0),:t.size(1)] = t
            else:
                out[i,:t.size(0)] = t
        return out

    return PhysicsBatch(stack("node",n),stack("pair",n,n),stack("topology",n,n),
                        stack("local",n),stack("spectrum",m),stack("material",n),
                        rows[0].strict_scale)
