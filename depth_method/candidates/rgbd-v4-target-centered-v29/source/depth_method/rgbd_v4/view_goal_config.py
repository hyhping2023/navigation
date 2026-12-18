"""Keep a bounded observation destination until its fresh view is obtained."""
from .goal_scan_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS

REVISION = 'rgbd-v4-target-centered-dev-v14'
PROFILE = dict(PARENT_PROFILE, revision=REVISION)
SETTINGS = dict(PARENT_SETTINGS, preserve_pending_view_goal=True)
