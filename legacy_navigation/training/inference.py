"""Load exported policies and retain recurrent state between camera observations."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as functional

from training.model import NavigationPolicy


class PolicyRunner:
    """Keep episode memory and turn predicted stop events into zero velocity.

    Args:
        checkpoint: Portable policy_latest.pt or policy_best.pt produced by training.
        device: Inference device, independent of training world size or optimizer.
        stop_threshold: Probability threshold to request stopping.
    """

    def __init__(self, checkpoint: Path, *, device: str = "cpu", stop_threshold: float = 0.5) -> None:
        if not 0 < stop_threshold < 1:
            raise ValueError("Stop threshold must lie between zero and one")
        self.artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if self.artifact["format_version"] != 1:
            raise ValueError("Unsupported policy format")
        self.device = torch.device(device)
        self.model = NavigationPolicy(self.artifact["config"], pretrained=False).to(self.device).eval()
        self.model.load_state_dict(self.artifact["model"])
        self.hidden = None
        self.stop_threshold = stop_threshold

    def reset(self) -> None:
        """Clear recurrent memory at episode start or when the target category changes."""
        self.hidden = None

    @torch.no_grad()
    def step(
        self, rgb: torch.Tensor, depth_mm: torch.Tensor, previous_action: torch.Tensor, target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Accept RGB [B,3,H,W] uint8, depth [B,1,H,W] millimeters and previous commands [B,2]."""
        size = (self.artifact["config"]["image_size"],) * 2
        rgb = (
            functional.interpolate(
                rgb.to(self.device).float(), size=size, mode="bilinear", align_corners=False, antialias=True
            )
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
        )
        depth = functional.interpolate(depth_mm.to(self.device).float(), size=size, mode="nearest").to(torch.uint16)
        output = self.model(
            rgb[:, None], depth[:, None], previous_action.to(self.device)[:, None], target.to(self.device), self.hidden
        )
        self.hidden = output["hidden"]
        probability = output["stop_logit"][:, 0].sigmoid()
        action = torch.where((probability >= self.stop_threshold)[:, None], 0.0, output["action"][:, 0])
        return {"action": action, "stop_probability": probability}
