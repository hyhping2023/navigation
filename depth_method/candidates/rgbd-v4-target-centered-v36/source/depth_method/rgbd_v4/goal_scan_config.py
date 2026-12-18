"""Observe locally on a continuous goal handover before distant exploration."""
from .view_alignment_config import PROFILE as P, SETTINGS as S
PROFILE=dict(P,revision='rgbd-v4-target-centered-dev-v13')
SETTINGS=dict(S,next_goal_local_scan=True,next_goal_scan_max_s=24.)
