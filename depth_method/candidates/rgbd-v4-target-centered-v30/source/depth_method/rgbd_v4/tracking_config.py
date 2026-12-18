"""Current-pose observation prefixes and measured SE2 handover readiness."""
from .handover_config import PROFILE as P, SETTINGS as S
PROFILE=dict(P,revision='rgbd-v4-target-centered-dev-v11')
SETTINGS=dict(S,bearing_current_origin_prefix=True,
              measured_motion_depth_initialization=True,
              pivot_translation_handover_guard=True)
