from __future__ import annotations

import torch
import torch.nn.functional as F


def formal_direction_mask(direction_evaluable: torch.Tensor, bidirectional: torch.Tensor) -> torch.Tensor:
    evaluable = direction_evaluable.nan_to_num(0.0).bool()
    bidir = bidirectional.nan_to_num(0.0).bool()
    return evaluable & ~bidir


def edge_existence_loss(logit: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logit, labels.float())


def direction_loss(logit: torch.Tensor, labels: torch.Tensor, direction_evaluable: torch.Tensor, bidirectional_mask: torch.Tensor) -> torch.Tensor:
    mask = formal_direction_mask(direction_evaluable, bidirectional_mask).float()
    if float(mask.sum().detach().cpu()) == 0.0:
        return logit.sum() * 0.0
    loss = F.binary_cross_entropy_with_logits(logit, labels.float(), reduction="none")
    return (loss * mask).sum() / mask.sum()


def combined_training_loss(
    edge_logit: torch.Tensor,
    edge_labels: torch.Tensor,
    direction_logit: torch.Tensor,
    direction_labels: torch.Tensor,
    direction_evaluable: torch.Tensor,
    bidirectional_mask: torch.Tensor,
    p0: torch.Tensor,
    p1: torch.Tensor,
    direction_weight: float = 0.5,
    consistency_weight: float = 0.0,
) -> torch.Tensor:
    return combined_loss_components(edge_logit, edge_labels, direction_logit, direction_labels, direction_evaluable, bidirectional_mask, p0, p1, direction_weight, consistency_weight)["total_loss"]


def combined_loss_components(
    edge_logit: torch.Tensor,
    edge_labels: torch.Tensor,
    direction_logit: torch.Tensor,
    direction_labels: torch.Tensor,
    direction_evaluable: torch.Tensor,
    bidirectional_mask: torch.Tensor,
    p0: torch.Tensor,
    p1: torch.Tensor,
    direction_weight: float = 0.5,
    consistency_weight: float = 0.0,
) -> dict[str, torch.Tensor | int]:
    if consistency_weight != 0.0:
        raise ValueError("formal route requires lambda_reg=0; p0-p1 consistency is prohibited")
    edge_loss = edge_existence_loss(edge_logit, edge_labels)
    dir_loss = direction_loss(direction_logit, direction_labels, direction_evaluable, bidirectional_mask)
    consistency = p1.sum() * 0.0
    mask = formal_direction_mask(direction_evaluable, bidirectional_mask)
    total = edge_loss + direction_weight * dir_loss + consistency_weight * consistency
    return {
        "edge_loss": edge_loss,
        "direction_loss": dir_loss,
        "consistency_loss": consistency,
        "total_loss": total,
        "edge_supervised_count": int(edge_labels.numel()),
        "direction_supervised_count": int(mask.sum().detach().cpu()),
    }
