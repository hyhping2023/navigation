from .transfer_observation_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS
REVISION="rgbd-v4-target-centered-dev-v29"
PROFILE=dict(PARENT_PROFILE,revision=REVISION,arrival_protocol="category_specific_front_or_basin_center_v1")
SETTINGS=dict(PARENT_SETTINGS,basin_front_free=True,basin_target_prompt="black container")
