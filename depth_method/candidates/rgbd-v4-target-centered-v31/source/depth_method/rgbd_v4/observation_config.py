"""Same numeric settings; observation is one bounded operation."""
from .unified_config import PROFILE as PARENT_PROFILE, SETTINGS
REVISION = "rgbd-v4-target-centered-dev-v22"
PROFILE = dict(PARENT_PROFILE, revision=REVISION)
