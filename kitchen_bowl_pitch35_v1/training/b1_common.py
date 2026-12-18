"""Shared feature/action conversion for the B1 behavior-cloning proof."""
from __future__ import annotations
import numpy as np
HISTORY = 4
# joints(18) + base xy(2) + yaw sin/cos(2) + t(1) + step(1)
FEATURE_DIM = 24

def frame_features(obs):
    joints = np.asarray(obs["joints"], dtype=np.float32)
    limits = np.asarray(obs["joint_limits"], dtype=np.float32)
    lo, hi = limits[:, 0], limits[:, 1]
    span = np.maximum(hi - lo, 1e-6)
    joints_n = 2.0 * (joints - lo) / span - 1.0
    x, y, yaw = (float(v) for v in obs["base_pose"])
    t = float(obs.get("t", 0.0)) / 120.0
    step = float(obs.get("step", 0)) / 600.0
    values = np.concatenate([joints_n,
                             np.array([x, y, np.sin(yaw), np.cos(yaw)], dtype=np.float32),
                             np.array([t, step], dtype=np.float32)]).astype(np.float32)
    if values.shape != (FEATURE_DIM,):
        raise ValueError(f"Unexpected feature shape {values.shape}")
    return values

def action_target(obs, action):
    limits = np.asarray(obs["joint_limits"], dtype=np.float32)
    lo, hi = limits[:, 0], limits[:, 1]
    span = np.maximum(hi - lo, 1e-6)
    joints = np.asarray(action.get("joints", obs["joints"]), dtype=np.float32)
    joints_n = 2.0 * (joints - lo) / span - 1.0
    vlim = np.asarray(obs.get("base_velocity_limits", [0.35, 0.8]), dtype=np.float32)
    vel = np.asarray(action.get("base_velocity", [0.0, 0.0, 0.0]), dtype=np.float32)
    vel_n = np.array([vel[0] / max(float(vlim[0]), 1e-6),
                      vel[1] / max(float(vlim[0]), 1e-6),
                      vel[2] / max(float(vlim[1]), 1e-6)], dtype=np.float32)
    done = np.float32(1.0 if action.get("done") is True else 0.0)
    return np.concatenate([joints_n, vel_n, [done]]).astype(np.float32)

def unnormalize_action(obs, action_n):
    limits = np.asarray(obs["joint_limits"], dtype=np.float32)
    lo, hi = limits[:, 0], limits[:, 1]
    joints = lo + ((np.asarray(action_n[:18], dtype=np.float32) + 1.0) * 0.5) * (hi - lo)
    joints = np.clip(joints, lo, hi)
    vlim = np.asarray(obs.get("base_velocity_limits", [0.35, 0.8]), dtype=np.float32)
    vel = np.array([action_n[18] * float(vlim[0]), action_n[19] * float(vlim[0]), action_n[20] * float(vlim[1])], dtype=np.float32)
    return joints, vel
