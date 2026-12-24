"""Parametric spherical lens populations, physical prescriptions and CUDA metrics."""
import numpy as np


class Scheduler:
    """Uniform initial bins. No historical prescriptions or training set are required."""
    def __init__(self,plan):
        self.plan=plan

    def intervals(self,rng,m,glass,n):
        low,high=(.045,.115) if glass else (.028,.145)
        w=np.ones(10)
        p=.5*w/w.sum()+.05
        b=np.searchsorted(p.cumsum(),(rng.permutation(n)+rng.random(n))/n)
        return low+(b+rng.random(n))*.1*(high-low)


def propose(job,table,mask,seed):
    m,d=mask.count('G'),len(mask)
    size=job.plan['starts']
    rng=np.random.default_rng(seed)
    # Random power allocation with both signs, plus a free lane.
    pos=rng.random((size,m))<.57
    pos[:,0]=~pos[:,-1]
    flip=rng.random(size)<.12
    pos[flip]=True
    masses=rng.uniform(.3,1.3,(size,m))
    vd=np.array([g['vd'] for g in table])
    crown,flint=np.where(vd>50)[0],np.where(vd<40)[0]
    ids=np.where(pos,rng.choice(crown,pos.shape),rng.choice(flint,pos.shape))
    free=rng.random((size,m))<.12
    ids[free]=rng.integers(len(table),size=int(free.sum()))
    waves=np.array([g['n'] for g in table])[ids]
    def share(select):
        weights=masses*select
        return weights/np.maximum(1e-9,weights.sum(1,keepdims=True))
    positive,negative=share(pos),share(~pos)
    # First-order chromatic power balance. The exact thick solve below sets EFL.
    a=(positive/vd[ids]).sum(1)
    b=(negative/vd[ids]).sum(1)
    neg=np.clip(a/np.maximum(b-a,.001),.25,1.4)*rng.uniform(.65,1.12,size)
    neg[flip]=0
    phi=positive*(1+neg[:,None])-negative*neg[:,None]
    base=np.ones((size,d,4),dtype=np.float64)
    q=np.zeros((size,d))
    element=-1
    z=np.zeros(size)
    rear=np.zeros(size)
    bends=rng.uniform(-1.55,1.55,(size,m))
    for i,typ in enumerate(mask):
        base[:,i,0]=z
        if typ=='G':
            element+=1
            ns=waves[:,element,:]
            base[:,i,1:]=ns
            dc=phi[:,element]/(ns[:,1]-1)
            front=bends[:,element]+dc/2 if i==0 or mask[i-1]=='A' else rear
            q[:,i]=front
            rear=front-dc
        elif i<d-1:
            q[:,i]=rear
        if i<d-1:
            z+=job.intervals(rng,m,typ=='G',size)
    # q[-1] is image shift. Last interface curvature is solved in the kernel.
    return np.column_stack((base.reshape(size,-1),q)),ids.astype(np.int16),phi


def lens_from(spec,mask,ids,z,shape,table):
    f=spec['efl']
    d=len(mask)
    after=np.cumsum([s=='G' for s in mask])
    ss=[dict(id=f'S{i+1}',z=float(z[i]*f),r=float(shape[d+i]*f),a4=0.,c=float(shape[i]/f),
             after=int(after[i]) if kind=='G' else 0) for i,kind in enumerate(mask)]
    return dict(surfaces=ss,glass=[table[j] for j in ids],
                stop=dict(z=-spec['stop']*f,r=f/2/spec['fno'],position='front'),image=float(shape[-1]*f))


def metrics(raw):
    """Three within-color variances plus displacement of the three centroids."""
    nr={5:48,21:128}[raw.shape[-3]]
    good=raw[...,0]
    totals=good.sum(-1)
    centers=raw[...,1:3]
    mean=(centers*good[...,None]).sum(-2)/np.maximum(totals[...,None],1)
    var=raw[...,3]**2+1.e6*((centers-mean[...,None,:])**2).sum(-1)
    rms=np.sqrt((good*var).sum(-1)/np.maximum(1,totals))
    worst=rms.max(-1)
    thru=good.min((-2,-1))/nr
    return worst,thru
