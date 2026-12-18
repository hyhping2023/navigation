"""Immutable query results; a route suggestion is never an actuator lease."""
from dataclasses import dataclass
from enum import Enum
import math
import numpy as np


class State(str, Enum):
    FREE = 'FREE_CERTIFIED'
    OCCUPIED = 'OCCUPIED'
    UNKNOWN = 'UNKNOWN'
    PENDING = 'PENDING'
    OUT_OF_MAP = 'OUT_OF_MAP'
    UNCERTAINTY_OVERLAP = 'UNCERTAINTY_OVERLAP'
    BUDGET_EXHAUSTED = 'BUDGET_EXHAUSTED'


def frozen_array(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class Version:
    geometry: int
    revision: int
    calibration: str
    body: str
    session: str = ''
    evidence: int = 0


@dataclass(frozen=True)
class Witness:
    sequence: int
    time_s: float
    pose_budget_m: float

    def eligible(self, now, budget, max_age, max_budget):
        return (all(math.isfinite(float(x)) for x in
                    [self.time_s, self.pose_budget_m, now, budget]) and
                0 <= now-self.time_s <= max_age and
                0 <= budget-self.pose_budget_m <= max_budget)


@dataclass(frozen=True)
class Query:
    state: State
    reason: str
    layer: str = ''
    occupied_xyz: tuple = ()
    missing_xyz: tuple = ()
    version: Version | None = None
    conservative_envelope: bool = False

    @property
    def valid(self):
        return self.state == State.FREE

    def report(self):
        return dict(valid=self.valid, reason=self.reason, layer=self.layer,
                    occupied_xyz=np.asarray(self.occupied_xyz, float).reshape(-1, 3),
                    missing_xyz=np.asarray(self.missing_xyz, float).reshape(-1, 3),
                    v2_state=self.state.value,
                    conservative_envelope=self.conservative_envelope,
                    map_revision=None if self.version is None else self.version.revision)

