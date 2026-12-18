"""Source qualification and chronological occupied-volume clearing."""
from dataclasses import dataclass
import math
from .contracts import Witness


@dataclass(frozen=True)
class EvidencePolicy:
    recent_s: float = 3.
    static_s: float = 120.
    minimum_sources: int = 2
    pose_budget_m: float = .025
    clear_sources: int = 4
    clear_interval_s: float = .2


class EvidenceStore:
    """Stores only proofs already validated against complete original volumes.

    A key identifies one EXACT required volume and geometry/calibration epoch.
    This store does not manufacture a proof from an endpoint or an empty cloud.
    """
    def __init__(self, policy=EvidencePolicy()):
        self.policy=policy;self.proofs={};self.last_hits={};self.last_time=-math.inf

    def observe(self, key, witness, *, occupied=False, complete_free=False):
        if occupied and complete_free:raise ValueError('Conflicting source labels')
        if not isinstance(witness,Witness) or not math.isfinite(witness.time_s):
            raise ValueError('A source witness is required')
        records=self.proofs.setdefault(key,[])
        if records and (witness.time_s<=records[-1][0].time_s or witness.sequence<=records[-1][0].sequence):
            raise ValueError('Sources must be distinct and chronological per volume')
        if occupied:self.last_hits[key]=witness
        records.append((witness,occupied,complete_free))
        self.last_time=max(self.last_time,witness.time_s)

    def occupied(self,key,now):
        hit=self.last_hits.get(key)
        if hit is None:return False
        count=0;last=-math.inf;p=self.policy
        for w,occupied,free in self.proofs.get(key,[]):
            if w.time_s>now or w.sequence<=hit.sequence:continue
            if occupied or not free:count=0;last=-math.inf;continue
            if w.time_s-last>=p.clear_interval_s-1e-10:
                count+=1;last=w.time_s
        # TTL never clears an obstacle. Repeated full measured proofs do.
        return count<p.clear_sources

    def qualify(self,key,now,budget):
        if self.occupied(key,now):return False,()
        p=self.policy;qualified=[]
        for w,occupied,free in reversed(self.proofs.get(key,[])):
            if not free or occupied:continue
            if not w.eligible(now,budget,p.static_s,p.pose_budget_m):continue
            qualified.append(w)
            if now-w.time_s<=p.recent_s or len(qualified)>=p.minimum_sources:
                return True,tuple(qualified)
        return False,tuple(qualified)

    def reset_geometry(self):
        # Callers re-express ORIGINAL measurements into a new store. Old
        # witnesses cannot gain the current timestamp through this operation.
        self.proofs.clear();self.last_hits.clear();self.last_time=-math.inf

