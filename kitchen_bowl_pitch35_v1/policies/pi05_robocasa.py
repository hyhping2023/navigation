"""Frozen RoboCasa π0.5 Human300 policy for the public kitchen-control-v1 endpoint.

The single published RGB view occupies the native left agent-view slot. The
unavailable wrist and right agent views receive black frames with the native
π0.5 image masks. Instructions pass through verbatim. At the suite's 5 Hz, five
successive decisions use the first five rows of the native 50-row prediction.
"""

import base64
import dataclasses
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import RLock

import numpy as np
from PIL import Image


CHECKPOINT = Path("/home/ubuntu/xli/cache/robocasa/pi05-pretrain-human300-75000")
CONFIG = "pi05_pretrain_human300"
REPLAN_STEPS = 5
_lock = RLock()
_plans = {}


@lru_cache(maxsize=1)
def _load_model():
    from openpi.policies import policy_config
    from openpi.shared import normalize
    from openpi.training import config

    train = config.get_config(CONFIG)
    stats = normalize.load(CHECKPOINT / "assets")
    # The training config otherwise opens the original Human300 dataset to
    # compute statistics. The release ships its corresponding inference stats.
    base = train.data.create_base_config(train.assets_dirs, train.model)
    data = dataclasses.replace(train.data, base_config=dataclasses.replace(base, norm_stats=stats))
    train = dataclasses.replace(train, data=data)
    policy = policy_config.create_trained_policy(train, CHECKPOINT, norm_stats=stats)
    return policy, (train.model.action_horizon, train.model.action_dim)


@lru_cache(maxsize=1)
def _adapter():
    from policies.pi05_l1 import L1Adapter

    return L1Adapter()


def _observation(obs):
    from openpi_client import image_tools

    if obs["rgb_encoding"] != "jpeg":
        raise ValueError("Expected a public JPEG observation")
    with Image.open(BytesIO(base64.b64decode(obs["rgb"], validate=True))) as image:
        rgb = image_tools.resize_with_pad(np.asarray(image.convert("RGB")), 224, 224)
    black = np.zeros_like(rgb)
    return {
        "observation/image": rgb,
        "observation/wrist_image": black,
        "observation/right_image": black,
        "observation/state": _adapter().state(obs),
        "prompt": obs["instruction"],
    }


def _infer_chunk(obs):
    import jax

    policy, noise_shape = _load_model()
    # The public step seed is drawn by the runner from its per-episode RNG.
    # Explicit diffusion noise makes sampling independent of HTTP call order.
    noise = np.asarray(jax.random.normal(jax.random.key(obs["step_seed"]), noise_shape))
    rows = np.asarray(policy.infer(_observation(obs), noise=noise)["actions"])
    if rows.shape != (noise_shape[0], 12) or not np.isfinite(rows).all():
        raise ValueError(f"Invalid RoboCasa action chunk of shape {rows.shape}")
    return rows[:REPLAN_STEPS].copy()


def act(obs):
    """Return an L1 command based solely on this episode's public control stream."""
    if obs["protocol"] != "kitchen-control-v1":
        raise ValueError("Expected a kitchen-control-v1 observation")
    episode = obs["episode_id"]
    step = obs["step"]
    offset = step % REPLAN_STEPS
    start = step - offset
    with _lock:
        if obs["reset"]:
            if step != 0:
                raise ValueError("Episode reset requires step 0")
            _plans.pop(episode, None)
        plan = _plans.get(episode)
        if plan is None or plan[0] != start:
            if offset:
                raise ValueError("Missing action chunk for this episode and step")
            plan = (start, _infer_chunk(obs))
            _plans[episode] = plan
        return _adapter().action(obs, plan[1][offset])
