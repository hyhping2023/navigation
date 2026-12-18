"""Bounded lateral observation when the same target is horizontally clipped."""
from .tracking_config import PROFILE as P, SETTINGS as S
PROFILE=dict(P,revision='rgbd-v4-target-centered-dev-v12')
SETTINGS=dict(S,clipped_staging_view_reposition=True,clipped_view_lateral_limit_m=.24)
