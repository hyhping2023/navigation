"""Keep v18 limits; require metric support before stopping initial exploration."""
from .view_refresh_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS

REVISION = 'rgbd-v4-target-centered-dev-v19'
PROFILE = dict(PARENT_PROFILE, revision=REVISION)
SETTINGS = dict(PARENT_SETTINGS)
