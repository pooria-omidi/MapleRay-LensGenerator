"""Build the current prescription from visible tokens and sparse predictions only."""
import torch

from ..models.encoding import check

# Layout of the imported OpticalSmall-v3 feature vocabulary.
CHANNEL_OFFSET = 16


def assemble_prescription(inputs, values):
    """Return [batch,element,5] normalized coordinates, topology and value coverage.

    Unavailable front coordinates denote cement, not a second zero-power surface.
    A hidden coordinate cannot become visible merely by clearing its edit bit.
    """
    x, layout, ctx = inputs.fields, inputs.layout, inputs.optical_context
    check(inputs.objective in ("masked","denoise") and ctx is not None and
          layout is not None and x.keys==layout.keys, "complete optical view required")
    edit = inputs.editable_mask
    check(values.shape==layout.valid.shape==edit.shape and edit.dtype==torch.bool
          and not (edit & ~layout.valid).any(), "invalid prescription edit mask")
    b,n = x.kind.shape
    row = torch.arange(b,device=values.device)[:,None]
    owners = ctx.owners
    present = owners >= 0
    check(owners.shape[0]==b and owners.shape[2]==5 and (owners<n).all(),"optical owners")
    query = layout.owner.masked_fill(~layout.valid,0)
    kind = (layout.kind-CHANNEL_OFFSET).masked_fill(~layout.valid,0)
    check(((kind>=0)&(kind<=5)).all() and ((query>=0)&(query<n)).all(),"invalid coordinate")
    positions = (x.position[row,query,0]*8).round().long()-1
    active = edit & (kind < 5)
    elem = positions.masked_fill(~active,0)
    check(((elem>=0)&(elem<owners.size(1))).all(),"bad lens index")
    expected = owners[row,elem,kind.clamp_max(4)]
    state = x.state[row,query,0]
    check(((~active) | ((expected==query) & (state==(1 if inputs.objective=="denoise" else 3)))).all(),
          "invalid optical write or locked parameter")
    # Write through a discard slot, never into a padded token or another active coordinate.
    index = query.masked_fill(~active,n)
    hits = torch.zeros((b,n+1),dtype=torch.long,device=query.device).scatter_add(1,index,active.long())
    check((hits[:,:n]<=1).all(),"duplicate optical coordinates")
    updates = values.new_zeros(b,n+1).scatter_add(1,index,values.masked_fill(~active,0))[:,:n]
    seen = (x.state[...,0]==1)|(x.state[...,0]==2)
    observed = x.values[...,0].to(values.dtype).masked_fill(~seen,0)
    token = torch.where(hits[:,:n]>0,updates,observed)
    available = seen | (hits[:,:n]>0)
    slots = owners.clamp_min(0)
    elements = token[row[:,:,None],slots].masked_fill(~present,0)
    complete = (~present | available[row[:,:,None],slots]).all((1,2))
    return elements, present, complete, active.any(1)


def surface_stack(elements, present):
    """Compile one physical interface per live slot. Axial distance precedes refraction."""
    front,rear,t,gap,k = elements.unbind(-1)
    glass = 1+k
    live = present[...,1]
    first = present[...,0] & live
    cemented = live & ~first
    after = torch.where(cemented,glass,torch.ones_like(k))
    exit_n = torch.cat((after[:,1:],torch.ones_like(k[:,:1])),1)

    def interleave(a,b):
        return torch.stack((a,b),-1).flatten(1)

    idx = torch.arange(live.shape[1],device=live.device)[None,:]
    topology = (live == (idx < live.sum(1,keepdim=True))) & (present[...,2]==live) & (
        present[...,4]==live) & (present[...,3]==(first & (idx>0))) & (present[...,0]==first)
    valid = (topology.all(1) & first[:,0] & ((~live)|((k>0)&(t>0))).all(1)
             & ((~present[...,3])|(gap>0)).all(1))
    return (interleave(front,rear),interleave(gap,t),interleave(glass,exit_n),
            interleave(first,live),valid)
