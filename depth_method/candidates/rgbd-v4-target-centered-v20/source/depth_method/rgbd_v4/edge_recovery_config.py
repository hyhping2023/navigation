"""Fresh local front geometry and bounded body-checked retreat; inherited limits."""
from .range_aware_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS

REVISION = 'rgbd-v4-target-centered-dev-v20'
PROFILE = dict(PARENT_PROFILE, revision=REVISION)
SETTINGS = dict(PARENT_SETTINGS)
