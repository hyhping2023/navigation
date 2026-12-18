"""Masked imitation losses and reducible offline metrics."""

from __future__ import annotations

import torch
import torch.nn.functional as functional


def compute_loss(prediction: dict, batch: dict, config: dict, positive_weight: float) -> torch.Tensor:
    """Normalize both velocity channels and upweight rare terminal stop examples."""
    scale = batch["action"].new_tensor(config["action_scale"])
    action_loss = functional.smooth_l1_loss(
        prediction["action"].float() / scale, batch["action"].float() / scale, reduction="none", beta=0.1
    ).mean(-1)
    stop_loss = functional.binary_cross_entropy_with_logits(
        prediction["stop_logit"].float(),
        batch["stop"].float(),
        pos_weight=scale.new_tensor(positive_weight),
        reduction="none",
    )
    mask = batch["mask"].float()
    return ((action_loss + config["stop_loss_weight"] * stop_loss) * mask).sum() / mask.sum().clamp_min(1)


def accumulate_metrics(prediction: dict, batch: dict, totals: torch.Tensor) -> None:
    """Accumulate frame count, absolute errors and unweighted stop confusion counts."""
    mask = batch["mask"]
    errors = (prediction["action"].float() - batch["action"]).abs()
    predicted_stop = prediction["stop_logit"].float().sigmoid() >= 0.5
    expected_stop = batch["stop"].bool()
    values = [
        mask.sum(),
        errors[..., 0][mask].sum(),
        errors[..., 1][mask].sum(),
        (predicted_stop & expected_stop & mask).sum(),
        (predicted_stop & ~expected_stop & mask).sum(),
        (~predicted_stop & expected_stop & mask).sum(),
    ]
    totals += torch.stack(values).to(totals.dtype)


def finalize_metrics(totals: torch.Tensor, action_scale: list[float]) -> dict:
    """Return offline action and stop metrics; these are not navigation success rates."""
    count, v_error, w_error, true_positive, false_positive, false_negative = totals.tolist()
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    v_mae, w_mae = v_error / max(1, count), w_error / max(1, count)
    return {
        "frames": int(count),
        "v_mae_m_s": v_mae,
        "w_mae_rad_s": w_mae,
        "stop_precision": precision,
        "stop_recall": recall,
        "stop_f1": f1,
        "stop_tp": int(true_positive),
        "stop_fp": int(false_positive),
        "stop_fn": int(false_negative),
        "selection_score": 0.5 * (v_mae / action_scale[0] + w_mae / action_scale[1]) + 0.2 * (1 - f1),
    }
