"""First-order constraints and spherical clearances. Positions and radii are in mm."""
import numpy as np
WAVES = (486.1327, 587.5618, 656.2725)


def matrix(lens,w=1,to_stop=False):
    a,b,c,d,n,z = 1.,0.,0.,1.,1.,0.
    stop=lens['stop']
    for s in lens['surfaces']:
        if to_stop and s['z']>stop['z']:
            break
        t=(s['z']-z)/n
        a+=t*c
        b+=t*d
        new=lens['glass'][s['after']-1]['n'][w] if s['after'] else 1.
        power=(new-n)*s['c']
        c-=power*a
        d-=power*b
        n,z=new,s['z']
    if to_stop:
        t=(stop['z']-z)/n
        a+=t*c
        b+=t*d
    return a,b,c,d


def first(lens,spec):
    a,b,c,d=matrix(lens)
    A,B,_,_=matrix(lens,to_stop=True)
    if abs(A)<1e-8 or abs(c)<1e-9:
        raise ValueError('singular_first_order')
    f=-1/c
    radius=lens['stop']['r']
    out=dict(efl=f,bfl=-a/c,fno=f*abs(A)/(2*radius),pupil_diameter=2*radius/abs(A))
    out['image_distance']=out['bfl']
    return out


def sag(s,q):
    c=s['c']
    return c*q/(1+np.sqrt(1-c*c*q))


def geometry(lens):
    ss=lens['surfaces']
    stop=lens['stop']
    if not (stop['r']>0 and stop['z']<ss[-1]['z']):
        return 'stop_position'
    if [s['after'] for s in ss if s['after']]!=list(range(1,len(lens['glass'])+1)) or ss[-1]['after']:
        return 'topology'
    last=None
    for s in ss:
        if s.get('a4',0.) != 0.:
            return 'unsupported_asphere'
        if s['r']<=0 or abs(s['c'])*s['r']>=.9999:
            return 'sag_domain'
        if last and last['after']==0 and s['after']==0:
            return 'empty_element'
        if last and last['z']<stop['z']<s['z'] and last['after']:
            return 'stop_in_glass'
        if last:
            q=np.linspace(0,min(last['r'],s['r'])**2,65)
            if np.min(s['z']-last['z']+sag(s,q)-sag(last,q))<.08:
                return 'edge_or_gap'
        q=np.linspace(0,min(stop['r'],s['r'])**2,65)
        delta=s['z']-stop['z']
        if delta==0 or np.min(np.sign(delta)*(delta+sag(s,q)))<.01:
            return 'stop_overlap'
        last=s
    if lens['image']<=last['z']+max(sag(last,np.linspace(0,last['r']**2,65)))+.1:
        return 'image_clearance'
    return None
