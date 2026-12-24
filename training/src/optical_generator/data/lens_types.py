"""Geometric descriptors for review and the explicitly isolated nominal form study. No T4 labels."""
import math


def require(cond,reason):
    if not cond:
        raise ValueError(reason)


def paraxial(surfaces,nd):
    """Return ABCD in reduced ray angle from the first to the last vertex, air outside."""
    a,b,c,d,n,z=1.,0.,0.,1.,1.,surfaces[0][0]
    for u,k,r,medium in surfaces:
        require(u>=z and math.isfinite(k) and r>0 and abs(k*r)<1,"inconsistent vertex or aperture")
        gap=(u-z)/n
        a,b=a+gap*c,b+gap*d
        n2=nd[medium-1] if medium else 1.
        p=(n2-n)*k
        c,d=c-p*a,d-p*b
        z,n=u,n2
    require(n==1. and abs(a*d-b*c-1.)<1.e-8,"incomplete air group")
    return a,b,c,d


def sign(v):
    return "+" if v>1.e-8 else "-" if v<-1.e-8 else "0"


def classify(surfaces,glass,image_z,stop_slot,internal_slots=()):
    """Classify structural observations separately from possible design families."""
    require(len(surfaces)>1 and surfaces[-1][3]==0 and
            [s[3] for s in surfaces if s[3]]==list(range(1,len(glass)+1)),"glass order")
    nd=[float(g["n"][1]) for g in glass]
    require(all(v>1. for v in nd),"glass index")
    a,b,c,d=paraxial(surfaces,nd)
    require(c<-1.e-10 and image_z>surfaces[-1][0],"positive imaging system")
    f=-1./c
    bfl=-a/c
    ttl=image_z-surfaces[0][0]
    count=len(nd)
    components=[]
    isolated=[]
    boundaries=[]
    start=0
    for i,(z,k,r,medium) in enumerate(surfaces):
        if medium:
            t=surfaces[i+1][0]-z
            n=nd[medium-1]
            other=surfaces[i+1][1]
            isolated.append((n-1)*(k-other+(n-1)*t*k*other/n))
        else:
            require(i>start,"air-only group")
            g=surfaces[start:i+1]
            components.append(dict(size=i-start,power=-paraxial(g,nd)[2],faces=[start,i]))
            if i<len(surfaces)-1:
                before=-paraxial(surfaces[:i+1],nd)[2]
                after=-paraxial(surfaces[i+1:],nd)[2]
                boundaries.append(dict(slot=len(isolated),left=before,right=after,face=i))
            start=i+1
    layout=[g["size"] for g in components]
    shape="·".join(map(str,layout))
    signs="".join(sign(e["power"]*f) for e in components)
    elements="".join(sign(v*f) for v in isolated)
    slots=[x["slot"] for x in boundaries]
    require(sum(layout)==len(isolated)==count and (stop_slot==0 or stop_slot in slots)
            and set(internal_slots)<=set(slots),"stop or component count")
    facts=[f"{count}片{len(layout)}组","含胶合" if count!=len(layout) else "全空气间隔",
           "前置光阑" if not stop_slot else "内部光阑"]
    tags=[]
    markers=[]
    def candidate(label,why):
        tags.append(label)
        markers.append(why)
    if count==2 and elements in ("-+","+-"):
        facts.append("异号双片")
    if layout==[1,1,1] and signs=="+-+":
        facts.append("正负正三片")
        if min(float(glass[0]["vd"]),float(glass[2]["vd"]))>float(glass[1]["vd"]):
            candidate("库克三片式候选","三片分离、光焦度正负正，两外片阿贝数都大于中片。")
    if layout==[1,1,2] and signs=="+-+":
        candidate("天塞型候选","四片三组，后两片胶合，三组等效光焦度依次为正、负、正。")
    if count==6 and 3 in slots:
        facts.append("六片有中央气隙")
        middle=next(p["face"] for p in boundaries if p["slot"]==3)
        inward=surfaces[middle][1]>0 and surfaces[middle+1][1]<0
        middle_stop=stop_slot==3 or 3 in internal_slots
        if layout==[1,2,2,1]:
            facts.append("六片四组镜像拓扑")
            if elements[0]==elements[-1]=="+" and inward and middle_stop:
                candidate("双高斯候选","六片四组 1·2·2·1，外片为正，中央两面朝向光阑凹入，中央气隙有原始或扫描位置。")
        elif elements=="++--++" and inward and middle_stop:
            candidate("分离式双高斯候选","六片，单片隔离符号 ++--++，中央两面朝向光阑凹入，中央气隙有原始或扫描位置。")
    for code,kind,limit in ((1,"摄远型候选",ttl/f<=.95),(-1,"反远距型候选",bfl/f>=1.05)):
        pool=[q for q in boundaries if code*q["left"]*f>.05 and -code*q["right"]*f>.05]
        if limit and pool:
            cut=max(pool,key=lambda q:min(abs(q["left"]),abs(q["right"])))
            parameter=f"TTL/EFL={ttl/f:.3f}" if code==1 else f"BFL/EFL={bfl/f:.3f}"
            candidate(kind,f"第{cut['slot']}片后分段，前后归一化功率 {cut['left']*f:+.3f}、{cut['right']*f:+.3f}，{parameter}。")
    return dict(elements=count,groups=len(layout),sizes=layout,layout=shape,powers=signs,isolated=elements,
             efl_mm=f,bfl_mm=bfl,ttl_mm=ttl,ttl_ratio=ttl/f,bfl_ratio=bfl/f,slots=slots,nominal_slot=stop_slot,
             components=components,isolated_power_per_mm=isolated,cuts=boundaries,
             facts=facts,candidates=tags,reasons=markers,application=None)
