"""Calibrated RGB render settings, independent of the navigation algorithm."""

from __future__ import annotations


def render_settings(config: dict) -> dict:
    requested = config.get("rendering", {})
    width = requested.get("width", 2560)
    height = requested.get("height", 1920)
    subframes = requested.get("rt_subframes", 8)
    if any(type(value) is not int or value < 1 for value in (width, height, subframes)):
        raise ValueError("Render width, height and rt_subframes must be positive integers")
    # The frozen calibrated input is 640x480. Preserve FOV and pixel integration;
    # archived reconstruct_rgb expects an integer, isotropic render scale.
    if width % 640 or height % 480 or width // 640 != height // 480:
        raise ValueError("RGB rendering must be an integer scale of calibrated 640x480")
    return {"width": width, "height": height, "rt_subframes": subframes,
            "policy_width": 640, "policy_height": 480,
            "semantic_scoring_width": 320, "semantic_scoring_height": 240,
            "rgb_render_scale": width // 640}


def capture_profile(archived_profile: dict, rendering: dict) -> dict:
    return {**archived_profile, "rgb_render_scale": rendering["rgb_render_scale"],
            "rt_subframes": rendering["rt_subframes"]}
