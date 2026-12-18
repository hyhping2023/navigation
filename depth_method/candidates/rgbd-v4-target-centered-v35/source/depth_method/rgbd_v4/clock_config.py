from .operable_config import PROFILE,SETTINGS
REVISION='rgbd-v4-target-centered-dev-v5'
PROFILE=dict(PROFILE,revision=REVISION)
SETTINGS=dict(SETTINGS,edge_update_step_rad=.05235987755982989,
    independent_map_observations=2,independent_map_interval_s=.2,
    physics_clock='verified_120_hz_with_raw_sensor_timestamps')
