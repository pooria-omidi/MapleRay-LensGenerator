"""ABCD propagation in (height, n*angle). No object or image translation."""
import torch
from .assembly import surface_stack


def matrix(curvature, distance, after, live, *, parallel=False):
    """Use mm / mm^-1 or a consistent normalized length. Ambient index is 1.

    parallel=True is the lightweight A,C reference. Include an air exit for a complete lens.
    """
    if (curvature.ndim!=2 or not curvature.is_floating_point() or live.dtype!=torch.bool
            or not (curvature.shape==distance.shape==after.shape==live.shape)):
        raise ValueError("expected aligned [B,S] surface tensors")
    if curvature.dtype in (torch.float16,torch.bfloat16):
        curvature, distance, after = curvature.float(), distance.float(), after.float()
    good = (torch.isfinite(curvature)&torch.isfinite(distance)&torch.isfinite(after)&
            (after>0)&(distance>=0))
    ok = (good|~live).all(1) & live.any(1)
    live = live & good
    curvature = curvature.masked_fill(~live,0)
    distance = distance.masked_fill(~live,0)
    after = after.masked_fill(~live,1)
    a = curvature.new_ones(curvature.shape[0])
    b = torch.zeros_like(a)
    c,d,n = b,a,a
    for i in range(curvature.shape[1]):
        new = torch.where(live[:,i],after[:,i],n)
        travel = distance[:,i]/n
        power = (new-n)*curvature[:,i]
        a = a+travel*c
        c = c-power*a
        if not parallel:
            b = b+travel*d
            d = d-power*b
        n = new
    if parallel:
        return torch.stack((a,c),-1), ok & torch.isfinite(a) & torch.isfinite(c)
    m = torch.stack((a,b,c,d),-1).reshape(-1,2,2)
    return m, ok & torch.isfinite(m).all((1,2))


def evaluate(elements, present, ctx, complete, adjustable, *, eps=1e-6):
    """Normalized ABCD and physical readback. Zero placeholders require validity masks."""
    curv,thickness,after,live,domain = surface_stack(elements,present)
    # Protect the full row before division, including out-of-domain trial prescriptions.
    f = ctx.focal_mm.to(elements.dtype)
    ok = complete & domain & torch.isfinite(f) & (f>0)
    f = torch.where(ok,f,torch.ones_like(f))
    m,valid = matrix(curv,thickness,after,live & ok[:,None])
    valid = valid & ok
    m = m.masked_fill(~valid[:,None,None],0)
    a,b,c,d = m.flatten(1).unbind(1)
    q = -c
    focal = valid & (q.abs()>eps)
    efl = f/q.masked_fill(~focal,1)
    efl = efl.masked_fill(~focal,0)
    out = dict(matrix=m,determinant=a*d-b*c,valid=valid,complete=complete,
               adjustable=adjustable,domain=domain,q=q,power=q/f,
               focal_valid=focal,near_afocal=valid & ~focal,negative=valid & (q<0),
               efl_mm=efl,bfl_mm=a*efl,efl_target_mm=f,
               active_surfaces=live.sum(1))
    u = ctx.object_distance_over_f
    if u is None:
        u = torch.zeros_like(f)
    known = valid & ctx.finite & torch.isfinite(u) & (u>0)
    u = u.masked_fill(~known,0)
    denominator = c*u+d
    conjugate = known & torch.isfinite(denominator) & (denominator.abs()>eps)
    magnification = conjugate.to(f.dtype)/denominator.masked_fill(~conjugate,1)
    out.update(conjugate_valid=conjugate,conjugate_singular=known & ~conjugate,
               magnification=magnification,
               image_distance_mm=torch.where(ctx.finite,-f*(a*u+b)*magnification,a*efl),
               image_distance_valid=torch.where(ctx.finite,conjugate,focal))
    pupil = torch.zeros_like(f)
    usable = torch.zeros_like(valid)
    if (ctx.stop_radius_mm is None)!=(ctx.stop_a is None):
        raise ValueError("need both physical stop radius and A_stop")
    if ctx.stop_radius_mm is not None:
        r,amp = ctx.stop_radius_mm,ctx.stop_a
        if r.shape!=f.shape or amp.shape!=f.shape:
            raise ValueError("invalid pupil dimensions")
        usable = (valid & ~ctx.finite & torch.isfinite(r) & (r>0)
                  & torch.isfinite(amp) & (amp.abs()>eps))
        pupil = 2*r.masked_fill(~usable,0)/amp.masked_fill(~usable,1).abs()
        usable = usable & torch.isfinite(pupil) & (pupil>0)
        pupil = pupil.masked_fill(~usable,0)
    independent = ctx.independent_pupil
    independent = usable & independent if independent is not None else torch.zeros_like(valid)
    fno_valid = usable & focal & (q>0)
    out.update(pupil_mm=pupil, pupil_valid=usable,independent_pupil=independent,
               fno_target=ctx.fno,fno_valid=fno_valid,
               fno=efl.masked_fill(~fno_valid,0)/pupil.masked_fill(~fno_valid,1))
    return out
