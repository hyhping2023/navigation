"""One explicit physics owner for unchanged classroom geometry."""
from .clock_config import PROFILE as P,SETTINGS as S
PROFILE=dict(P,revision='rgbd-v4-target-centered-dev-v6')
SETTINGS=dict(S,single_physics_scene='/World/PhysicsScene')
