"""Loss functions for training fighting game agents.

Key insight: SmeshBot BC data has ~69% no-attack frames, so standard BCE
teaches the agent "attack only 31% of the time." At inference with
threshold=0, the attack button is OFF 69% of the time, causing the
agent to stall (approach but never attack).

Solutions:
1. PosWeightBCE: upweight attack=1 frames so both classes contribute
   equally to the gradient. pos_weight = neg_count/pos_count = 0.691/0.309 = 2.24.
2. FocalLoss: down-weight easy examples (confident predictions),
   focusing gradient on uncertain frames (attack transitions).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_pos_weights(targets: torch.Tensor) -> torch.Tensor:
    """Compute per-button pos_weight from target statistics.

    For each action button, pos_weight = neg_count / pos_count.
    This balances BCE so that 0-targets and 1-targets contribute
    equally to the gradient.

    Args:
        targets: (B, 4) binary action tensor

    Returns:
        (4,) pos_weight tensor for BCE loss
    """
    pos_count = targets.sum(dim=0).clamp(min=1)  # (4,)
    neg_count = (1 - targets).sum(dim=0).clamp(min=1)  # (4,)
    return neg_count / pos_count  # (4,)


# ctx:annotate balanced_bce_with_logits
def balanced_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """BCE with per-button class-balanced pos_weight.

    Automatically computes pos_weight from the target distribution
    in the current batch, then applies weighted BCE.

    This fixes the "agent learns to not attack" problem where
    69% no-attack frames in BC data bias the model toward
    always predicting attack=0.
    """
    pos_weight = compute_pos_weights(targets)
    return F.binary_cross_entropy_with_logits(
        logits, targets.float(), pos_weight=pos_weight, reduction=reduction
    )


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: float | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Focal loss for binary classification.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Where p_t = p if y=1, (1-p) if y=0.

    gamma > 0 reduces the loss for well-classified examples (p_t > 0.5),
    focusing gradient on hard examples where the model is uncertain.
    This is useful when most frames are "easy" (the model confidently
    predicts approach/no-attack) but the important frames (attack
    transitions, edge-guard moments) are "hard" (the model is uncertain).

    Args:
        logits: (..., 4) raw logits
        targets: (..., 4) binary targets
        gamma: focusing parameter (0 = standard BCE, 2 = strong focusing)
        alpha: class balancing weight (None = auto from targets)
        reduction: "mean", "sum", or "none"
    """
    # Compute probabilities
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1 - probs) * (1 - targets)

    # Compute modulating factor: (1 - p_t)^gamma
    modulating_factor = (1 - p_t) ** gamma

    # Compute base BCE (per-element, no reduction)
    bce = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")

    # Apply focal modulation
    focal_loss = modulating_factor * bce

    # Apply alpha balancing if requested
    if alpha is not None:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        focal_loss = alpha_t * focal_loss

    if reduction == "mean":
        return focal_loss.mean()
    elif reduction == "sum":
        return focal_loss.sum()
    else:
        return focal_loss
