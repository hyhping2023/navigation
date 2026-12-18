"""Decision/execution boundary, independent of wheel drivers and geometric guards.

This contract does not authorize physical motion. The runtime must separately
check geometry, current localization, braking and sensor freshness.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ObservationKey:
    episode_id: str
    goal_id: str
    goal_epoch: int
    observation_id: int
    map_version: int


@dataclass(frozen=True)
class MotionRequest:
    request_id: str
    observation: ObservationKey
    skill: str
    signed_amount: float
    phase: str


@dataclass(frozen=True)
class SegmentFeedback:
    request_id: str
    skill: str
    requested_amount: float
    measured_progress: float | None
    unused_request_diagnostic_only: float | None
    termination_reason: str
    goal_status: str = "unchanged"
    needs_new_vlm_decision: bool = True


class SegmentContract:
    """Hold at most one bounded motion; never queue the unused request."""

    def __init__(self, maximum_duration_s: float = 2.0):
        if not math.isfinite(maximum_duration_s) or maximum_duration_s <= 0:
            raise ValueError("Invalid maximum segment duration")
        self.maximum_duration_s = maximum_duration_s
        self.active: MotionRequest | None = None
        self.requests: dict[str, MotionRequest] = {}
        self.feedback: dict[str, SegmentFeedback] = {}

    def submit(self, request: MotionRequest, current: ObservationKey) -> bool:
        """True means newly accepted into the contract, not safe to move."""
        if request.observation != current:
            raise ValueError("stale_observation_or_epoch")
        previous = self.requests.get(request.request_id)
        if previous is not None:
            if previous != request:
                raise ValueError("request_id_reused_with_different_content")
            return False  # Idempotent: replay never restarts a finished action.
        if self.active is not None:
            raise ValueError("cancel_active_request_before_replacement")
        if request.skill not in {"translate", "rotate"}:
            raise ValueError("Not a motion request")
        limit = 0.5 if request.skill == "translate" else math.radians(20)
        if not math.isfinite(request.signed_amount) or not 0 < abs(request.signed_amount) <= limit:
            raise ValueError("invalid_motion_amount")
        if not request.request_id:
            raise ValueError("missing_request_id")
        self.requests[request.request_id] = request
        self.active = request
        return True

    def tick(self, measured_progress: float | None, elapsed_s: float, *,
             checkpoint: bool = False, safety_stop: bool = False,
             cancelled: bool = False, pose_valid: bool = True) -> SegmentFeedback | None:
        if self.active is None:
            return None
        if not math.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError("invalid_elapsed_time")
        if measured_progress is not None and not math.isfinite(measured_progress):
            measured_progress = None
        request = self.active
        direction = math.copysign(1.0, request.signed_amount)
        # Completion tolerance must be strictly smaller than even a tiny request.
        tolerance = min(abs(request.signed_amount) * 0.1,
                        0.002 if request.skill == "translate" else math.radians(0.5))
        reason = None
        if cancelled:
            reason = "cancelled"
        elif safety_stop:
            reason = "risk_stop"
        elif not pose_valid or measured_progress is None:
            reason = "pose_uncertain"
        elif checkpoint:
            reason = "observation_checkpoint"
        elif elapsed_s >= self.maximum_duration_s:
            reason = "segment_time_limit"
        elif direction * measured_progress >= abs(request.signed_amount) - tolerance:
            reason = "request_bound"
        if reason is None:
            return None
        unused = request.signed_amount - measured_progress if measured_progress is not None else None
        result = SegmentFeedback(request.request_id, request.skill, request.signed_amount,
                                 measured_progress, unused, reason)
        self.feedback[request.request_id] = result
        self.active = None
        return result

    def snapshot(self) -> dict:
        return {"active": asdict(self.active) if self.active else None,
                "feedback": [asdict(item) for item in self.feedback.values()],
                "automatic_continuation_queue": []}
