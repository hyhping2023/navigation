"""Keep destinations stable and consider the observed extent before arrival."""
from .entry_heading_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS

REVISION = 'rgbd-v4-target-centered-dev-v17'
PROFILE = dict(PARENT_PROFILE, revision=REVISION)
SETTINGS = dict(PARENT_SETTINGS, committed_staging_goal=True,
    joint_staging_view=True, staging_view_border_fraction=.03,
    combined_clipped_view_move=True)
