"""Reuse the existing observation/geometry limits; enable a new explicit contract."""
from .staging_plan_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS

REVISION = 'rgbd-v4-target-centered-dev-v18'
PROFILE = dict(PARENT_PROFILE, revision=REVISION)
SETTINGS = dict(PARENT_SETTINGS)
