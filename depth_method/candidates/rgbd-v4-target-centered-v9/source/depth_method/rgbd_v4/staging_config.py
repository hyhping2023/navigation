"""Map-anchored front reference, orient after reaching staging."""
from .scene_config import PROFILE as P,SETTINGS as S
PROFILE=dict(P,revision="rgbd-v4-target-centered-dev-v7")
SETTINGS=dict(S,staging_observe_s=3.,edge_reference_is_map_anchored=True,staging_tangent_offsets_m=[0.,-.06,.06,-.12,.12,-.18,.18,-.24,.24])
