"""Brake before stopped confirmation; no forward motion outside final window."""
from .endpoint_config import PROFILE as P,SETTINGS as S
PROFILE=dict(P,revision="rgbd-v4-target-centered-dev-v9")
SETTINGS=dict(S,explicit_arrival_brake=True,mapped_local_entry_reference=True,local_entry_reference_max_s=24.)
