"""Nominal form bits and condition scaling for OpticalSmall-v3."""
import math

from .unified.record import check

LABELS=("库克三片式候选","天塞型候选","摄远型候选","反远距型候选")
WIDTH=42
SIZE=15


def attributes(geometry):
    """Deliberately exclude application, material identity, RMS, real-valued powers, BFL and TTL."""
    n,g=geometry["elements"],geometry["groups"]
    require=geometry["powers"]
    parts=[int(s not in geometry["slots"] and s<n) for s in range(1,8)]
    h=[int(i==n) for i in range(2,9)]+[int(i==g) for i in range(1,9)]
    h+=parts+[int(x=="+") for x in require]+[0]*(8-g)+[int(x=="-") for x in require]+[0]*(8-g)
    h+=[int(m in geometry["candidates"]) for m in LABELS]
    check(len(h)==WIDTH and sum(parts)==n-g and sum(h[:SIZE])==2,"form encoding")
    return h


def scale_spec(values):
    f,no,angle=values
    return [math.log(f/50),math.log(no/5.6),angle/10.-1.]
