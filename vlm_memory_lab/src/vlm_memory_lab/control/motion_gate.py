"""Latch an active request off before wheel writes when its evidence fails.

The diagnostic setup lease is a deliberately separate fixed-start test path.
It must never be synthesized from a nominal, uncalibrated depth result.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MotionLease:
    request_id: str
    anchor_id: str
    issued_s: float
    valid_until_s: float
    geometry_supported: bool
    budgets_validated: bool
    signed_speed_m_s: float
    yaw_speed_rad_s: float
    stop_horizon_s: float
    kind: str = "nominal_depth"


class LatchedMotionGate:
    def __init__(self, *, allow_fixed_setup_diagnostic=False):
        self.allow_diagnostic = allow_fixed_setup_diagnostic
        self.failed_requests = {}
        self.last_time_s = -math.inf

    def filter(self, request_id, v, w, now_s, *, anchor_id, tracking_valid, lease):
        if not all(math.isfinite(x) for x in [v,w,now_s]) or now_s < self.last_time_s or now_s < 0:
            raise ValueError("invalid_gate_time_or_motion")
        self.last_time_s = now_s
        reason = self.failed_requests.get(request_id)
        if reason:
            return 0.,0.,{"allowed":False,"reason":"latched_"+reason,"request_id":request_id}
        if not tracking_valid:reason="tracking_invalid"
        elif lease is None:reason="missing_motion_lease"
        elif not request_id or request_id != lease.request_id:reason="lease_request_mismatch"
        elif anchor_id != lease.anchor_id:reason="lease_anchor_mismatch"
        elif (not all(math.isfinite(x) for x in [lease.issued_s,lease.valid_until_s]) or
              not lease.issued_s <= now_s < lease.valid_until_s):reason="motion_lease_expired_or_noncausal"
        elif (not all(math.isfinite(x) for x in [lease.signed_speed_m_s,lease.yaw_speed_rad_s,lease.stop_horizon_s]) or
              lease.stop_horizon_s <= 0 or abs(v-lease.signed_speed_m_s)>1e-12 or
              abs(w-lease.yaw_speed_rad_s)>1e-12):reason="lease_motion_mismatch"
        elif now_s+lease.stop_horizon_s > lease.valid_until_s:reason="lease_does_not_cover_stop"
        elif not lease.geometry_supported:reason="complete_body_volume_unproven"
        elif lease.kind == "privileged_fixed_setup_diagnostic":
            reason=None if self.allow_diagnostic else "diagnostic_lease_forbidden"
        elif lease.kind != "nominal_depth":reason="unknown_motion_lease_kind"
        elif not lease.budgets_validated:reason="uncalibrated_evidence_budgets"
        if reason:
            self.failed_requests[request_id]=reason
            return 0.,0.,{"allowed":False,"reason":reason,"request_id":request_id}
        return v,w,{"allowed":True,"reason":lease.kind,"request_id":request_id}
