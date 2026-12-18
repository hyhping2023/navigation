"""Current control contract; retired observation branches are not active flags."""
from .edge_recovery_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS

REVISION = 'rgbd-v4-target-centered-dev-v21'
RETIRED_PROFILE = ('maximum_center_recoveries','maximum_observation_moves')
RETIRED_SETTINGS = ('clipped_staging_view_reposition', 'preserve_pending_view_goal',
    'combined_clipped_view_move', 'completed_view_depth_bridge',
    'completed_view_bridge_max_s','completed_view_bridge_max_translation_m',
    'completed_view_bridge_support_interval_s','completed_view_bridge_min_sources')
PROFILE = {k:v for k,v in PARENT_PROFILE.items() if k not in RETIRED_PROFILE}
PROFILE['revision'] = REVISION
SETTINGS = {k:v for k,v in PARENT_SETTINGS.items() if k not in RETIRED_SETTINGS}
