"""U2, public U1 views -> CPU pretraining tensors. Never open a record or supervision here."""
from dataclasses import dataclass, replace
from types import SimpleNamespace as NS

import numpy as np
import torch

from .compiler import PermissionCompiler, launch_blocks
from .record import check, key
from ...models.encoding import TYPES, FieldBatch
from ...contracts.small_v3 import QueryBatch, PhysicsBatch
from ..v3.physics import physical_view, combine_physics, CATALOG, WAVES
from ..v3.queries import signatures

GROUPS = ("mask","stop_pupil","image_focus","field_wave","beam","environment_glass","merit")
# Each relation has a distinct reverse. IDs 20..63 are reserved for U2.
LINKS = ("mask_face","stop_face","entrance_stop","image_last","focus_image","field_set",
         "wave_set","sets","beam_stop","beam_field","environment_glass","merit_image",
         "merit_fields","merit_waves","field_wave","glass_wave","detector_image",
         "system_first","beam_wave","mask_stop","pupil_beam","image_system")
CHANNELS = ("T1.gap_before","T2.next","T3.efl_mm","T3.rms_um","T4.gap_response",
            "T5.gap_repair","T6.similarity","T7.hit_xyz","T8.worst_rms","T9.split")


@dataclass(frozen=True)
class Tables:
    group: torch.Tensor             # [B,N] 0 absent, 1..7
    field_wave_weight: torch.Tensor # [B,F,W]
    valid: torch.Tensor
    field_owner: torch.Tensor
    wave_owner: torch.Tensor
    pupil_xy: torch.Tensor          # [B,P,2] normalized sampling, not a polygon
    pupil_valid: torch.Tensor
    beam_owner: torch.Tensor


@dataclass(frozen=True)
class U2Batch:
    fields: FieldBatch
    physics: PhysicsBatch
    tables: Tables
    query: QueryBatch
    channel: str
    signature: tuple


class Tokens:
    def __init__(self):
        self.rows,self.edges = [],{}

    def add(self,name,values=(),group=0,role=0,pos=(),hidden=False):
        i = len(self.rows)
        check(len(values)<=8 and len(pos)<=4,"slot overflow")
        state = [0 if x is None else 1 for x in values]+[4]*(8-len(values))
        if hidden:
            state[0]=3
        self.rows.append((TYPES.index(name),role,[0. if x is None else x for x in values]
                          +[0.]*(8-len(values)),state,list(pos)+[0.]*(4-len(pos)),group))
        return i

    def link(self,i,j,name):
        code = name if isinstance(name,int) else 20+2*LINKS.index(name)
        check(i!=j and (i,j) not in self.edges and 0<code<63,"duplicate or invalid relation")
        self.edges[i,j],self.edges[j,i] = code,code+1

    def fields(self,t,binding):
        n = len(self.rows)
        kind,role,v,state,pos,g = zip(*self.rows)
        edge = np.zeros((n,n),dtype=np.int64)
        for ij,code in self.edges.items():
            edge[ij]=code
        f = FieldBatch(t,torch.tensor([kind]),torch.tensor([role]),torch.tensor([v],dtype=torch.float32),
            torch.tensor([state]),torch.tensor([pos],dtype=torch.float32),torch.from_numpy(edge)[None],
            torch.ones(1,n,n,dtype=torch.bool),(binding,))
        return f,torch.tensor(g)


def optical_tokens(tok,s,t,query):
    attach,add = tok.link,tok.add
    add("TASK")
    d = s.get("design")
    add("SPEC",() if d is None else (d["efl_mm"]/100,d["fno"]/16,d["half_field_rad"]))
    faces,elements,gaps = [],[],{}
    for i,r in enumerate(s["surfaces"]):
        z = r.get("z_mm")
        faces.append(add("SURFACE",[100*r["c_mm_inv"]],pos=[i/16,0 if z is None else z/100,
                                                          float(z is not None)]))
        if i:
            attach(faces[-2],faces[-1],1)
    for i,r in enumerate(s["surfaces"][:-1]):
        dz = r["interval_mm"]
        if r["after"]:
            g = s["materials"][r["after"]-1]
            e = add("ELEMENT",[dz/100],pos=[i/16])
            material = add("MATERIAL",[g["nd"]-1,g["vd"]/100,g["partial_gF"]],6,pos=[i/16])
            elements.append(e)
            attach(e,faces[i],3)
            attach(e,faces[i+1],5)
            attach(e,material,7)
            attach(material,faces[i],9)
        else:
            check((dz is None)==(t=="T1" and i+1==s["structure"]["element_faces"][query["position"]][0]),
                  "gap cut")
            gap = add("GAP",[None if dz is None else dz/100],pos=[i/16],hidden=dz is None)
            gaps[i+1]=gap
            attach(gap,faces[i],11)
            attach(gap,faces[i+1],13)
    return faces,elements,gaps


def conditions(tok,s,faces):
    add,link = tok.add,tok.link
    stop,im,sys = s.get("stop"),s.get("image"),s.get("environment")
    grid = s.get("sampling")
    masks = s.get("masks",[])
    materials = [j for j,row in enumerate(tok.rows) if row[0]==TYPES.index("MATERIAL")]
    if sys:
        system = add("SYSTEM",[None,None,sys["object_n"],sys["image_n"],sys["ambient_n"]],6,1)
        link(system,faces[0],"system_first")
        for m in materials:
            link(system,m,"environment_glass")
    if stop:
        r = stop["radius_mm"]/100
        st = add("STOP",[stop["z_mm"]/100,r,r,*[x/100 for x in stop["center_mm"]],stop["rotation_rad"]],2,1)
        pupil = add("PUPIL",[s["entrance"]["z_mm"]/100,s["entrance"]["diameter_mm"]/100,0.,0.],2,1)
        link(st,faces[0],"stop_face")
        link(pupil,st,"entrance_stop")
    for i,m in enumerate(masks):
        if m is None:
            continue
        check(m["shape"]=="circle" and m["face"]==i,"aperture host")
        a,b = m["clear_mm"]/100,m["inner_mm"]/100
        mech = m["mechanical_mm"]
        host = add("MASK",[a,a,b,b,*[x/100 for x in m["offset_mm"]],m["rotation_rad"],
                           None if mech is None else mech/100],1,1,pos=[i/16])
        link(host,faces[i],"mask_face")
        if stop:
            link(host,st,"mask_stop")
    if im:
        check(im["mode"]=="fixed","image protocol")
        image = add("IMAGE",[im["from_last_mm"]/100,im["curvature"]*100,
                             *[x/100 for x in im["offset_mm"]],*im["tilt_rad"]],3,1)
        focus = add("FOCUS",[im["z_mm"]/100,None,None,None,None,None],3,1)
        link(image,faces[-1],"image_last")
        link(focus,image,"focus_image")
        if sys:
            link(image,system,"image_system")
    field,wave,weights,points,beam = [],[],[],[],-1
    if grid:
        check(tuple(w["nm"] for w in grid["waves"])==WAVES and
              [w["primary"] for w in grid["waves"]]==[False,True,False],"fixed F/d/C")
        check(grid["beam"]=="parallel" and grid["aiming"]=="front_stop_direct","beam")
        fs,sp = add("FIELD_SET",[],4,1),add("SPECTRUM",[],4,1)
        link(fs,sp,"sets")
        for f in grid["fields"]:
            k = add("FIELD",[f["x_rad"],f["y_rad"],0.,f["h"],f["weight"]],4,1+int(f["reference"]))
            link(k,fs,"field_set")
            field.append(k)
        for w in grid["waves"]:
            k = add("WAVELENGTH",[w["nm"]/1000,w["weight"],None,None],4,1+int(w["primary"]))
            link(k,sp,"wave_set")
            for m in materials:
                link(m,k,"glass_wave")
            for j in field:
                link(j,k,"field_wave")
            wave.append(k)
        weights = grid.get("weights",[])
        if weights:
            a = np.asarray(weights)
            check(a.shape==(len(field),len(wave)) and a.min()>=0 and abs(a.sum()-1)<1e-6,"joint weights")
        if stop:
            points = grid["pupil_xy"]
            check(points and all(x*x+y*y<=1.000001 for x,y in points),"pupil domain")
            beam = add("BEAM",[0.,0.,r,r,0.,0.,1.,grid["waves"][1]["nm"]/1000],5,1)
            link(beam,st,"beam_stop")
            link(beam,fs,"beam_field")
            link(beam,sp,"beam_wave")
            link(beam,pupil,"pupil_beam")
    if "merit" in s:
        m = s["merit"]
        check((m["centroid"],m["aggregation"],m["direction"])==
              ("common_polychromatic","max_field_rms","min"),"merit protocol")
        g = m["gates"]
        merit = add("MERIT",[g["max_rms_um"]/100,g["efl_relative"],g["fno_relative"],
                             g["min_clearance_mm"]/100,float(g["positive_bfl"]),m["frequency_lp_mm"],
                             g["min_throughput_per_wave"],m["tie_um"]],7,1)
        if im:
            link(merit,image,"merit_image")
        link(merit,fs,"merit_fields")
        link(merit,sp,"merit_waves")
    return field,wave,weights,points,beam


def physical(s,f,t,ch,q,faces):
    # Reuse v3 optical equations on a projection of the public side only.
    # The accumulator resets across a cut. chain_for explicitly removes that interval.
    z,ss = 0.,[]
    for r in s["surfaces"]:
        ss.append(dict(z=z,after=r["after"] or 0,c=r["c_mm_inv"]))
        z += r["interval_mm"] or 0.
    row = dict(final=dict(surfaces=ss,glass=s["materials"]),waves_nm=WAVES,catalog_sha256=CATALOG)
    lens = NS(groups=[i for i,g in enumerate(s["structure"]["groups"]) for _ in g])
    req = NS(task_id=t,element_index=q["position"],strict_scale=True,mode="pretrain",channel=ch)
    p,_ = physical_view(row,lens,f,req)
    if p.spectrum.ndim!=4:
        p = replace(p,spectrum=torch.zeros(1,1,3,12))
    if t=="T7":
        # An arrival at the target says nothing about the outgoing medium.
        p.local[0,faces[-1]].zero_()
        if len(ss)>1 and ss[-2]["after"]:
            last = f.kind[0].eq(TYPES.index("ELEMENT")).nonzero()[-1,0]
            p.local[0,last,2:6]=0
            p.local[0,last,14:18]=0
    for i,h in enumerate(faces):
        z = s["surfaces"][i].get("z_mm")
        if z is not None:
            for obj,slot in (("stop",4),("image",5)):
                if obj in s:
                    diff = (z-s[obj]["z_mm"])/100
                    p.node[0,h,slot]=diff if slot==4 else -diff
                    p.node[0,h,slot+6]=1
    return p


def questions(view,s,t,faces,elements,gaps):
    q = view["query"]
    k = q["position"]
    cond = [0.]*16
    owner = 0
    launch = None
    channels = [int(t[1])]
    if t=="T1":
        owner = gaps[s["structure"]["element_faces"][k][0]]
        channels=[3]
    elif t=="T2":
        owner = faces[-1]
        cond[:3]=[k<8,k<8,k>=2]
    elif t=="T3":
        channels = [0] if view["channel"]=="T3.efl_mm" else list(range(1,22))
    elif t in ("T4","T5"):
        start = s["structure"]["element_faces"][k][0]
        owner = gaps[start]
        gap = s["surfaces"][start-1]["interval_mm"]
        cond[:2] = [gap/100,s["design"]["efl_mm"]/100]
        if t=="T4":
            cond[2]=q["step_mm"]
        else:
            cond[2:5]=[*q["bounds_mm"],q["writable"]]
    elif t=="T7":
        owner = faces[-1]
        a = np.concatenate(list(launch_blocks(view)))
        launch = np.zeros((len(a),80),dtype=np.float32)
        launch[:,:8] = np.column_stack((a[:,0],np.arctan2(a[:,7],a[:,8]),a[:,1:3],
                        a[:,9]/1000,np.full(len(a),k/16),np.full(len(a),s["stop"]["radius_mm"]/100),a[:,10]))
        launch[:,16:24]=1
        launch[:,32:40]=np.column_stack((a[:,3:6]/100,a[:,6:9],a[:,10],a[:,9]/1000))
        launch[:,56:64]=1
        channels=[k]*len(a)
    elif t=="T9":
        owner = elements[k]
        g = q["rear"]
        start = s["structure"]["element_faces"][k][0]
        current = s["materials"][s["surfaces"][start]["after"]-1]
        check(q["action"]=="split" and q["new_face"]=="plane" and q["radius_rule"]=="min_adjacent","T9")
        cond[0]=1.
        cond[8:13]=[q["fraction"],g["nd"]-1,g["vd"]/100,float(g==current),0.]
    return owner,channels,cond,launch


def row(view,i):
    t,ch = view["channel"].split(".")
    s = view["sides"][i]
    tok = Tokens()
    faces,els,gaps = optical_tokens(tok,s,t,view["query"])
    tables = conditions(tok,s,faces)
    f,group = tok.fields(t,key(["U2.1",view["channel"],s,view["query"]]))
    p = physical(s,f,t,ch,view["query"],faces)
    return NS(fields=f,inputs=NS(physics=p),group=group,tables=tables,
              query=questions(view,s,t,faces,els,gaps))


def pack_views(views,*,pad_to=None):
    """Same-channel public dictionaries only. Pair rows remain contiguous."""
    check(bool(views),"empty batch")
    channel = views[0]["channel"]
    check(channel in CHANNELS,"channel")
    t = channel.split(".")[0]
    paired = t in ("T6","T8")
    policy = PermissionCompiler()._cfg["channels"][channel]
    permitted = set(policy["public"]+policy.get("conditional",[]))
    allowed = {"structure","surfaces","materials"} | permitted
    if "stop" in permitted:
        allowed.add("entrance")
    if "media" in permitted:
        allowed.add("environment")
    allowed -= {"geometry","media"}
    for v in views:
        check(set(v)=={"channel","sides","scale_mm","query"} and v["channel"]==channel
              and v["scale_mm"]==100 and len(v["sides"])==1+paired,"public batch")
        for side in v["sides"]:
            check(set(side)<=allowed,"forbidden public group")
            if channel in ("T3.rms_um","T8.worst_rms"):
                check(all(side.get(k) for k in ("image","masks","stop","sampling","merit"))
                      and all(side["masks"]),"required imaging conditions")
            if t=="T7":
                check(len(side["surfaces"])==v["query"]["position"] and
                      side["surfaces"][-1]["after"] is None,"ray prefix")
            if t=="T2":
                check(len(side["structure"]["element_faces"])==v["query"]["position"] and
                      side["surfaces"][-1]["after"] is None,"next prefix")
    rows = [row(v,i) for v in views for i in range(len(v["sides"]))]
    b = len(rows)
    size = max(r.fields.kind.size(1) for r in rows)
    n = pad_to or size
    check(size<=n<=256,"length bucket")
    keys = tuple(r.fields.keys[0] for r in rows)
    def stack(name):
        xs = [getattr(r.fields,name)[0] for r in rows]
        square = name in ("relations","visible")
        z = xs[0].new_zeros((b,n,n) if square else (b,n,*xs[0].shape[1:]))
        for j,x in enumerate(xs):
            if square:
                z[j,:len(x),:len(x)] = x
            else:
                z[j,:len(x)] = x
        return z
    f = FieldBatch(t,*(stack(k) for k in ("kind","role","values","state","position","relations","visible")),keys)
    nf,nw,npupil = (max(len(r.tables[j]) for r in rows) for j in (0,1,3))
    groups = torch.zeros(b,n,dtype=torch.long)
    w = torch.zeros(b,nf,nw)
    valid = torch.zeros_like(w,dtype=torch.bool)
    fo,wo = (torch.full((b,x),-1,dtype=torch.long) for x in (nf,nw))
    xy = torch.zeros(b,npupil,2)
    ok = torch.zeros(b,npupil,dtype=torch.bool)
    for j,r in enumerate(rows):
        groups[j,:len(r.group)] = r.group
        fld,wav,a,points,_ = r.tables
        if fld:
            fo[j,:len(fld)] = torch.tensor(fld)
            wo[j,:len(wav)] = torch.tensor(wav)
        if a:
            w[j,:len(fld),:len(wav)] = torch.tensor(a)
            valid[j,:len(fld),:len(wav)] = True
        if points:
            xy[j,:len(points)] = torch.tensor(points)
            ok[j,:len(points)] = True
    tables = Tables(groups,w,valid,fo,wo,xy,ok,torch.tensor([r.tables[4] for r in rows]))
    owner,channels,cond,launch = zip(*(r.query for r in rows))
    ids = torch.tensor(channels)
    q = QueryBatch(t,torch.tensor(owner)[:,None].expand_as(ids),ids,torch.ones_like(ids,dtype=torch.bool),keys,
                   launch=torch.from_numpy(np.stack(launch)) if t=="T7" else None,
                   ray_ids=torch.arange(ids.size(1)).expand_as(ids) if t=="T7" else None,
                   condition=torch.tensor(cond,dtype=torch.float32)[:,None,:] if t not in ("T1","T3","T7") else None,
                   partners=tuple(keys[j^1] for j in range(b)) if paired else ())
    return U2Batch(f,combine_physics(rows,n),tables,q,channel,signatures(q))
