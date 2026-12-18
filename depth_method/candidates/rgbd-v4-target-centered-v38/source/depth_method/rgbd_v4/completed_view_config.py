"""Reuse one complete stopped view for a bounded final staging relocation."""
from .view_goal_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS

REVISION='rgbd-v4-target-centered-dev-v15'
PROFILE=dict(PARENT_PROFILE,revision=REVISION)
SETTINGS=dict(PARENT_SETTINGS,completed_view_depth_bridge=True,
    completed_view_bridge_max_s=24.,completed_view_bridge_max_translation_m=.24,
    completed_view_bridge_support_interval_s=.2,completed_view_bridge_min_sources=2)
