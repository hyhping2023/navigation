from .direct_faucet_config import PROFILE as PARENT_PROFILE, SETTINGS as PARENT_SETTINGS
REVISION="rgbd-v4-target-centered-dev-v27"
PROFILE=dict(PARENT_PROFILE,revision=REVISION)
SETTINGS=dict(PARENT_SETTINGS,transfer_observation_radius_m=1.5)
