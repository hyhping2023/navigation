"""Compute staging from the aligned final camera view."""
from .staging_config import PROFILE as P,SETTINGS as S
PROFILE=dict(P,revision="rgbd-v4-target-centered-dev-v8")
SETTINGS=dict(S,endpoint_centered_staging=True,lock_first_edge_reference=True,soft_route_reconnect=True,target_endpoint_tolerance_m=.015,entry_heading_is_committed=True,require_fresh_horizontal_center=True,staging_gap_floor_m=.40)
