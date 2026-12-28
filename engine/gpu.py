"""GPU search and verification with NumPy, NVRTC and the NVIDIA driver."""
from __future__ import annotations
import ctypes as c
import os
from pathlib import Path
import numpy as np
from anneal import refine

HERE = Path(__file__).resolve().parent
P, I, D = c.c_void_p, c.c_int, c.c_double
ref = c.byref


def check(code):
    if code:
        raise RuntimeError(f"NVIDIA driver or NVRTC error {code}. Check the driver or switch to CPU.")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def cuda_source():
    return (HERE/"iris.cu").read_bytes() + b"\n" + (HERE/"cuda_search.cu").read_bytes()


def driver():
    if os.name!="nt":
        raise RuntimeError("This CUDA adapter requires Windows. Choose CPU.")
    try:
        drv=c.WinDLL("nvcuda.dll", winmode=0x800)
        check(drv.cuInit(0))
        gpu=I()
        check(drv.cuDeviceGet(ref(gpu), 0))
    except (OSError,RuntimeError) as exc:
        raise RuntimeError("An NVIDIA GPU and CUDA driver are required. Choose CPU.") from exc
    return drv,gpu


class IrisKernel:
    def __init__(self, location):
        drv,dev=driver()
        self.driver=drv
        self.context=P()
        check(drv.cuDevicePrimaryCtxRetain(ref(self.context),dev))
        check(drv.cuCtxSetCurrent(self.context))
        name=c.create_string_buffer(256)
        check(drv.cuDeviceGetName(name,len(name),dev))
        self.name=name.value.decode("utf8","replace")
        major,minor=I(),I()
        check(drv.cuDeviceGetAttribute(ref(major),75,dev))
        check(drv.cuDeviceGetAttribute(ref(minor),76,dev))
        self.dll_directory=os.add_dll_directory(str(location))
        self.builtins=c.WinDLL(str(location/"nvrtc-builtins64_128.dll"))
        rt=self.rt=c.WinDLL(str(location/"nvrtc64_120_0.dll"))
        prog = P()
        src = cuda_source()
        check(rt.nvrtcCreateProgram(ref(prog),src,b'cuda_search.cu',0,None,None))
        try:
            arch = f'{major.value}{minor.value}'
            opts = (c.c_char_p*3)(b'--std=c++17',b'--fmad=false',f'-arch=sm_{arch}'.encode())
            rc = rt.nvrtcCompileProgram(prog,len(opts),opts)
            if rc:
                size = c.c_size_t()
                check(rt.nvrtcGetProgramLogSize(prog,ref(size)))
                buf = c.create_string_buffer(size.value)
                check(rt.nvrtcGetProgramLog(prog,buf))
                raise RuntimeError(buf.value.decode())
            size = c.c_size_t()
            check(rt.nvrtcGetCUBINSize(prog,ref(size)))
            binary = c.create_string_buffer(size.value)
            check(rt.nvrtcGetCUBIN(prog,binary))
        finally:
            rt.nvrtcDestroyProgram(ref(prog))
        self.module=P()
        check(drv.cuModuleLoadData(ref(self.module),binary))
        self.functions={}
        for name in ('optimize','audit'):
            self.functions[name]=P()
            check(drv.cuModuleGetFunction(ref(self.functions[name]),self.module,name.encode()))


    def launch(self,name,blocks,threads,arrays,scalars,outputs):
        """Explicit owned buffers per job. A blocking device read finishes the default stream."""
        driver=self.driver
        buffers=[]
        try:
            for a in arrays:
                require(a.dtype==np.float64 and a.flags.c_contiguous,"CUDA input layout mismatch.")
                ptr=P()
                check(driver.cuMemAlloc_v2(ref(ptr),c.c_size_t(a.nbytes)))
                buffers.append(ptr)
                check(driver.cuMemcpyHtoD_v2(ptr,P(a.ctypes.data),c.c_size_t(a.nbytes)))
            args=buffers+[I(v) if isinstance(v,int) else D(v) for v in scalars]
            params=(P*len(args))(*(c.addressof(a) for a in args))
            check(driver.cuLaunchKernel(self.functions[name],blocks,1,1,threads,1,1,0,None,params,None))
            for i in outputs:
                a=arrays[i]
                check(driver.cuMemcpyDtoH_v2(P(a.ctypes.data),buffers[i],c.c_size_t(a.nbytes)))
        finally:
            for ptr in reversed(buffers):
                driver.cuMemFree_v2(ptr)


class Job:
    def __init__(self,kernel,spec):
        self.kernel=kernel
        self.f=spec['fno']
        self.args=(float(self.f),float(np.deg2rad(spec['halfField'])),float(spec['stop']),float(spec['efl']))
        self.grids={}
        for nf,nr,phase in ((3,12,.07),(5,48,.37),(21,128,1.23)):
            j=np.tile(np.arange(nr),3*nf)
            angle=np.repeat(np.linspace(0,self.args[1],nf),3*nr)
            az=phase+j*2.399963229728653
            r=np.sqrt((j+.5)/nr)/(2*self.f)
            rays=np.column_stack((r*np.cos(az),r*np.sin(az),np.sin(angle),np.cos(angle)))
            self.grids[nf]=np.ascontiguousarray(rays)

    def optimize(self,data,steps):
        b,width=data.shape
        d=width//5
        require(width==5*d and 3<=d<=16 and 0<=steps<=42,"CUDA parameter layout mismatch.")
        out=np.zeros((b,steps+1,d+4))
        self.kernel.launch("optimize",b,108,[data,self.grids[3],out],[d,*self.args,steps],[2])
        return out

    def measure(self,data,q,nf):
        b,d=q.shape
        nr={5:48,21:128}[nf]
        require(data.shape==(b,5*d),"CUDA trace layout mismatch.")
        out=np.zeros((b,nf,3,4))
        shapes=np.zeros((b,2*d+1))
        self.kernel.launch("audit",b*nf,3*nr,
                           [data,q,self.grids[nf],out,shapes],[d,*self.args,nf,nr],[3,4])
        return out,shapes


def group_power(base,q,lo,hi,front):
    """-C of the normalized d-line transfer matrix in (y, n u); [lo,hi] includes air exit."""
    A,C,n = 1.,0.,1.
    for j in range(lo,hi+1):
        nt = base[:,j,2]
        C = C-(nt-n)*(front if j==lo else q[:,j])*A
        if j < hi:
            A = A+(base[:,j+1,0]-base[:,j,0])*C/nt
        n = nt
    return -C


def steer(scheduler,table,mask,seed,propose):
    """Keep a control lane. Target power at one *free* front interface before normal optimization."""
    cpu,glass,_ = propose(scheduler,table,mask,seed)
    rng = np.random.default_rng(seed+9000000)
    m,d = len(cpu),len(mask)
    base,q = cpu[:,:4*d].reshape(m,d,4),cpu[:,4*d:]
    ends = [j for j,x in enumerate(mask) if x=="A"]
    # Last curvature is the whole-system EFL solve. Never alter that constraint.
    spans = list(zip([0]+[h+1 for h in ends[:-2]],ends[:-1]))
    weight = np.array([1. if h-l==1 else 4. for l,h in spans])
    group = rng.choice(len(spans),m,p=weight/weight.sum())
    lane = np.arange(m)%4
    # lane 0 is untouched. 1/2 are balanced signed weak targets, 3 aims at a proxy reversal.
    for k,(lo,hi) in enumerate(spans):
        intercept = group_power(base,q,lo,hi,0.)
        slope = group_power(base,q,lo,hi,1.)-intercept
        boundary = intercept+slope*q[:,hi]
        target = np.where(lane==1,-1.,1.)*rng.uniform(.012,.093,m)
        target = np.where(lane==3,boundary*rng.uniform(.2,.78,m),target)
        candidate = (target-intercept)/np.where(abs(slope)>.02,slope,np.nan)
        take = (group==k)&(lane!=0)&(abs(candidate)<=3.5)&(abs(target)>.002)
        q[take,lo] = candidate[take]
        achieved = group_power(base,q,lo,hi,q[:,lo])
        require(np.allclose(achieved[take],target[take],rtol=0,atol=1e-10),"power solve")
        reverse = take&(lane==3)&(slope>0)
        require(np.all((achieved[reverse]*(q[reverse,lo]-q[reverse,hi]))<0),"power reversal")
    return cpu,glass


def generate(kernel, scheduler, spec, mask, seed, table, propose, annealing=None):
    """Use POWER steering for air-separated groups, then Iris DLS on CUDA."""
    if mask.count("A")>=2:
        pop,glass=steer(scheduler,table,mask,seed,propose)
    else:
        pop,glass,_=propose(scheduler,table,mask,seed)
    job=Job(kernel,spec)
    plan=scheduler.plan
    d=len(mask)
    def cost(data):
        value=job.optimize(data,0)[:,0,d]
        return np.where(value>=0,value,np.inf)
    slots, selected = refine(pop, glass, mask, seed, plan["shortlist"], cost, annealing)
    if not len(slots):
        return dict(slots=slots)
    trace=job.optimize(selected,plan["iterations"])
    require(np.all(trace[:,:,d]>=0) and np.all(np.diff(trace[:,:,d],axis=1)<=0),"CUDA solver divergence.")
    # Only the final prescription is eligible for display and export.
    q=np.ascontiguousarray(trace[:,-1,:d])
    five,shape=job.measure(selected,q,5)
    dense,_=job.measure(selected,q,21)
    return dict(slots=slots,selected=selected,glass=glass[slots],
                shape=shape, five=five, dense=dense, history=trace)
