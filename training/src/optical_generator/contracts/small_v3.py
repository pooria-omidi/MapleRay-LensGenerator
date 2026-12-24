"""Shared types for the v3 inspection path. Targets never travel in EncoderInputs."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import TYPE_CHECKING

from torch import Tensor

if TYPE_CHECKING:
    from ..models.encoding import FieldBatch

OBJECTIVES = tuple(f"T{i}" for i in range(1, 10))
POLICY = "optical.small_v3.visibility.v1"
ALLOWED = ("spec", "visible_elements", "visible_topology")
BUCKETS = (32, 64, 128, 256)


class V3Error(ValueError):
    def __init__(self, code: str, field: str, reason: str = ""):
        self.code, self.field, self.reason = code, field, reason
        super().__init__(f"{code} [{field}] {reason}".strip())


def require(condition, code, field, reason=""):
    if not condition:
        raise V3Error(code, field, reason)


@dataclass(frozen=True)
class SourceRecordV3:
    row: dict
    job: int
    digest: str
    variant: str = "source"
    snapshot_digest: str = ""
    verified_content: str = ""

    @staticmethod
    def fingerprint(row):
        return sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class EvidenceRef:
    job: int
    attempt_id: str
    group: str
    split: str
    source_digest: str
    snapshot_digest: str
    release: str
    status: str
    reason: str


@dataclass(frozen=True)
class ViewRequest:
    task_id: str = "T1"
    element_index: int = 1
    channel: str = "gap_before"
    mode: str = "pretrain"
    stage: str = "final"
    policy: str = POLICY
    allowed_inputs: tuple[str, ...] = ALLOWED
    purpose: str = "inspection"
    physics: bool = False
    strict_scale: bool = False
    fields: tuple[int, ...] = ()
    surface: int = 0
    # Ordered public launch grid (ray number, field fraction, px, py), d line.
    launches: tuple[tuple[int,float,float,float], ...] = ()
    prefix: int = 0
    change_mm: float = 0.
    bounds_mm: tuple[float,float] = (-.5,.5)
    writable: bool = True
    action: str = ""
    fraction: float = .5
    material_id: int = 0


@dataclass(frozen=True)
class PhysicsBatch:
    """Packed value/validity pairs. Positive material references are 1-based."""
    node: Tensor        # [B,N,12]
    pair: Tensor        # [B,N,N,16]
    topology: Tensor    # [B,N,N,K] directed, unique extra relation ids
    local: Tensor       # [B,N,24]
    spectrum: Tensor    # [B,M,3,12] canonical F,d,C
    material: Tensor    # [B,N] material use token -> spectrum row
    strict_scale: bool


@dataclass(frozen=True)
class BatchLimits:
    buckets: tuple[int, ...] = BUCKETS
    padding: str = "batch_max"
    max_rows: int = 32
    max_tokens: int = 2048
    max_pairs: int = 262144


@dataclass(frozen=True)
class EncoderInputs:
    fields: FieldBatch
    mode: str
    policy: str
    physics: PhysicsBatch | None = None
    query_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryBatch:
    task_id: str
    owner: Tensor
    channel: Tensor
    valid: Tensor
    binding: tuple[str, ...]
    # Public condition tensors only. No target event or measured label.
    launch: Tensor | None = None
    ray_ids: Tensor | None = None
    condition: Tensor | None = None
    partners: tuple[str,...] = ()


@dataclass(frozen=True)
class Targets:
    value: Tensor
    valid: Tensor
    query_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskView:
    inputs: EncoderInputs
    queries: QueryBatch
    targets: Targets | None
    audit: dict


@dataclass(frozen=True)
class TaskBatch:
    inputs: EncoderInputs
    queries: QueryBatch
    targets: Targets | None
    audit: tuple[dict, ...]


@dataclass(frozen=True)
class Trace:
    h0: Tensor
    layers: tuple[Tensor, ...]
    attention: tuple[Tensor, ...]
    physics: dict | None = None


@dataclass(frozen=True)
class V3Memory:
    h: Tensor
    valid: Tensor
    task_id: str
    binding: tuple[str, ...]
    trace: Trace | None = None
    query_owner: Tensor | None = None
    query_keys: tuple[str, ...] = ()
    surfaces: Tensor | None = None
    kind: Tensor | None = None
    relations: Tensor | None = None
    formal_origin: object | None = None


@dataclass(frozen=True)
class Prediction:
    task_id: str
    values: Tensor
    query_keys: tuple[str, ...] = ()
    quantity: str = ""
    attention: Tensor | None = None
