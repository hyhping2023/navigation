"""Causal category-conditioned RGB-D behavior cloning baseline."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.ops.misc import FrozenBatchNorm2d


class InputDtypeFrozenBatchNorm2d(FrozenBatchNorm2d):
    """Preserve activation dtype when ZeRO keeps frozen statistics in FP32 buffers."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Apply fixed normalization without promoting BF16 activations to FP32."""
        scale = self.weight.float() * (self.running_var.float() + self.eps).rsqrt()
        bias = self.bias.float() - self.running_mean.float() * scale
        return value * scale.to(value.dtype).reshape(1, -1, 1, 1) + bias.to(value.dtype).reshape(1, -1, 1, 1)


def freeze_batch_statistics(module: nn.Module) -> None:
    """Use fixed ImageNet statistics independently of the per-rank microbatch size."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            frozen = InputDtypeFrozenBatchNorm2d(child.num_features, eps=child.eps)
            frozen.load_state_dict(
                {key: value for key, value in child.state_dict().items() if key != "num_batches_tracked"}
            )
            setattr(module, name, frozen)
        else:
            freeze_batch_statistics(child)


def prepare_observations(rgb: torch.Tensor, depth_mm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize RGB and preserve an explicit depth-validity channel (0 means invalid)."""
    rgb = rgb.float() / 255.0
    mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    depth_m = depth_mm.float() / 1000.0
    valid = (depth_m >= 0.2) & (depth_m <= 8.0)
    depth = torch.cat((torch.where(valid, depth_m / 8.0, 0.0), valid.float()), dim=2)
    return (rgb - mean) / std, depth


class NavigationPolicy(nn.Module):
    """Encode RGB-D and category history, then predict bounded velocities and stop logits.

    Args:
        config: Model configuration including velocity limits and GRU dimensions.
        pretrained: Load torchvision ImageNet weights; only rank zero may download.
    """

    def __init__(self, config: dict, *, pretrained: bool = True) -> None:
        super().__init__()
        self.rgb_encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        freeze_batch_statistics(self.rgb_encoder)
        self.rgb_encoder.fc = nn.Identity()
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(2, 32, 5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.category = nn.Embedding(config["num_categories"], 32)
        self.previous_action = nn.Sequential(nn.Linear(2, 32), nn.SiLU())
        hidden = config["hidden_size"]
        self.fusion = nn.Sequential(nn.Linear(512 + 128 + 32 + 32, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.memory = nn.GRU(
            hidden, hidden, config["gru_layers"], batch_first=True, dropout=0.1 if config["gru_layers"] > 1 else 0.0
        )
        self.action_head = nn.Linear(hidden, 2)
        self.stop_head = nn.Linear(hidden, 1)
        self.register_buffer("action_scale", torch.tensor(config["action_scale"], dtype=torch.float32))

    def forward(
        self,
        rgb: torch.Tensor,
        depth_mm: torch.Tensor,
        previous_action: torch.Tensor,
        target: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Process a clip, or one new frame with the previous recurrent hidden state."""
        batch, steps = rgb.shape[:2]
        rgb, depth = prepare_observations(rgb, depth_mm)
        dtype = next(self.rgb_encoder.parameters()).dtype
        rgb_features = self.rgb_encoder(rgb.flatten(0, 1).to(dtype)).reshape(batch, steps, -1)
        depth_features = self.depth_encoder(depth.flatten(0, 1).to(dtype)).reshape(batch, steps, -1)
        category = self.category(target)[:, None, :].expand(-1, steps, -1)
        previous = self.previous_action((previous_action / self.action_scale).to(dtype))
        fused = self.fusion(torch.cat((rgb_features, depth_features, category, previous), dim=-1))
        recurrent_dtype = self.memory.weight_ih_l0.dtype
        recurrent_input = fused.to(recurrent_dtype).contiguous()
        if hidden is not None:
            hidden = hidden.to(recurrent_dtype).contiguous()
        # cuDNN 9.7 supports this BF16 GRU's training path but rejects its inference path.
        # Keep AMP convolutions, use FP32 recurrent compute for DDP, and use native BF16
        # recurrence when evaluating ZeRO's BF16 parameters.
        cudnn_enabled = torch.backends.cudnn.enabled and not (
            fused.is_cuda and recurrent_dtype == torch.bfloat16 and not self.training
        )
        with torch.autocast(device_type=fused.device.type, enabled=False), torch.backends.cudnn.flags(
            enabled=cudnn_enabled
        ):
            memory, hidden = self.memory(recurrent_input, hidden)
        # The expert never reverses: sigmoid bounds linear speed to [0, max_v].
        raw = self.action_head(memory)
        normalized = torch.stack((raw[..., 0].sigmoid(), raw[..., 1].tanh()), dim=-1)
        return {
            "action": normalized * self.action_scale,
            "stop_logit": self.stop_head(memory).squeeze(-1),
            "hidden": hidden,
        }
