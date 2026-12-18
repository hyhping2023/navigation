"""Resolve the front and final image windows before committing a straight entry."""
from .completed_view_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS

REVISION='rgbd-v4-target-centered-dev-v16'
PROFILE=dict(PARENT_PROFILE,revision=REVISION)
SETTINGS=dict(PARENT_SETTINGS,pre_entry_joint_heading=True)
