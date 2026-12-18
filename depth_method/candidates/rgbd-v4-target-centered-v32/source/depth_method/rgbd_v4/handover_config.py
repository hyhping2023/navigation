"""Stable instance measurements and bounded map updates during task handover."""
from .arrival_config import PROFILE as P, SETTINGS as S
PROFILE=dict(P,revision='rgbd-v4-target-centered-dev-v10')
SETTINGS=dict(S,stable_view_measurement_updates=True,
              optional_task_loop_closure=False,map_correction_temporal_restore=True)
