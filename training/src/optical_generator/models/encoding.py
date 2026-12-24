"""Typed optical inputs. Continuous slots must already be in declared model units."""
from dataclasses import dataclass, fields, replace
import torch
from torch import Tensor, nn

TASKS = ("structure", "prescription", "value", "evolution")
TYPES = ("PAD TASK SPEC SYSTEM OBJECT GROUP ELEMENT SURFACE STOP IMAGE FIELD WAVELENGTH "
         "MATERIAL GAP COEFF BEAM MASK PUPIL DETECTOR FOCUS SPECTRUM FIELD_SET RAY "
         "HISTORY SOURCE CONFIGURATION VARIABLE MERIT ACTION").split()
D = 128


def check(ok, message):
    if not ok:
        raise ValueError(message)


def mlp(a, h, b):
    return nn.Sequential(nn.Linear(a, h), nn.GELU(), nn.Linear(h, b))


class Batch:
    def to(self, device):
        return replace(self, **{f.name: getattr(self, f.name).to(device)
                               for f in fields(self) if isinstance(getattr(self, f.name), Tensor)})


@dataclass
class FieldBatch(Batch):
    task: str
    kind: Tensor                 # B,N; zero is padding
    role: Tensor                 # B,N
    values: Tensor               # B,N,8
    state: Tensor                # 0 missing, 1 visible, 2 locked, 3 hidden, 4 N/A
    position: Tensor             # B,N,4 optical coordinates, never generation step
    relations: Tensor            # B,N,N directed edge types, zero is absent
    visible: Tensor              # B,N,N bool
    keys: tuple                  # per-sample binding for owner maps

    @property
    def valid(self):
        return self.kind != 0


@dataclass
class Layout(Batch):
    owner: Tensor
    kind: Tensor
    component: Tensor
    bounds: Tensor               # B,T,4 lower/upper and presence flags
    valid: Tensor
    keys: tuple


@dataclass
class Details(Batch):
    vectors: Tensor              # B,M,128
    allowed: Tensor              # B,Q,M per-query permission


@dataclass
class Memory:
    h: Tensor
    valid: Tensor
    task: str
    keys: tuple
    kind: Tensor
    attention: tuple = ()
    layers: tuple = ()


class ObjectEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.numeric = mlp(24, 64, 32)
        self.semantic = mlp(64, 64, 32)
        self.fuse = mlp(96, 128, D)

    def forward(self, x, status, role, position, context):
        base = self.numeric(torch.cat([x, status.flatten(1)], -1))
        joint = self.semantic(torch.cat([role, position], -1))
        return self.fuse(torch.cat([base, joint, context], -1))


class FieldEncoder(nn.Module):
    def __init__(self, *, task_names=TASKS):
        super().__init__()
        self.task_names = tuple(task_names)
        self.objects = nn.ModuleDict({k: ObjectEncoder() for k in TYPES[2:]})
        self.task = nn.Embedding(len(self.task_names), D)
        self.roles = nn.Embedding(128, 32)
        self.states = nn.Embedding(5, 2)
        self.position = mlp(4, 64, 32)
        self.edges = nn.Embedding(64, 64, padding_idx=0)
        self.context = nn.Linear(64, 32, bias=False)
        self.types = nn.Embedding(len(TYPES), D, padding_idx=0)

    def forward(self, f, *, position_delta=None):
        b, n = f.kind.shape
        valid = f.valid
        pairs = valid[:, :, None] & valid[:, None, :]
        check(f.task in self.task_names and n and len(f.keys) == b, "task or sample keys")
        check((f.kind[:, 0] == 1).all() and (f.kind[:, 1:] != 1).all(), "one leading TASK required")
        check(f.values.shape == f.state.shape == (b,n,8) and f.position.shape == (b,n,4)
              and f.role.shape == (b,n), "field dimensions")
        check(f.visible.dtype == torch.bool and f.visible.shape == f.relations.shape == (b,n,n),
              "invalid visibility")
        mask = pairs & f.visible
        check(mask.any(-1)[valid].all(), "valid query has no readable key")
        edge_id = f.relations.masked_fill(~mask, 0)
        rel = self.edges(edge_id) * edge_id.ne(0).unsqueeze(-1)
        context = self.context(rel.sum(2) / edge_id.ne(0).sum(2, keepdim=True).clamp_min(1))
        x = self.types(f.kind)
        x[:, 0] = x[:, 0] + self.task.weight[self.task_names.index(f.task)]
        for i in f.kind.unique().tolist():
            if i < 2:
                continue
            at = f.kind == i
            state = f.state[at]
            v = f.values[at].masked_fill((state != 1) & (state != 2), 0.)
            pos = f.position[at]
            check(torch.isfinite(v).all() and torch.isfinite(pos).all(), "nonfinite field")
            position = self.position(pos)
            if position_delta is not None:
                position = position + position_delta[at]
            x[at] = x[at] + self.objects[TYPES[i]](
                v, self.states(state), self.roles(f.role[at]), position, context[at])
        return x, rel, mask
