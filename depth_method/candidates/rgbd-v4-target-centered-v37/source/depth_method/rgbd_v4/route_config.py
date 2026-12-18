"""Existing numeric settings; consistent route reserve and continuation."""
from .observation_config import PROFILE as PARENT_PROFILE, SETTINGS
REVISION = "rgbd-v4-target-centered-dev-v23"
PROFILE = dict(PARENT_PROFILE, revision=REVISION)
