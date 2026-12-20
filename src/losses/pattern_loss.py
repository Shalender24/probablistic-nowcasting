"""Loss functions for storm-cell pattern segmentation and multitask combined training.

Integrates Masked Binary Cross-Entropy with Soft Dice loss to supervise
binary storm masks, ignoring invalid pixels completely.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.forecast_loss import MaskedMAELoss, SpatialKLLoss


def _validate_pattern_shapes(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> None:
    """Validate that pred, target, and mask have identical shapes."""
    if pred.shape != target.shape or pred.shape != mask.shape:
        raise ValueError(
            f"Tensor shape mismatch: pred {pred.shape}, target {target.shape}, "
            f"and mask {mask.shape} must have identical dimensions."
        )


class MaskedBCEDiceLoss(nn.Module):
    """Combined Masked BCE + Soft Dice loss for binary pattern segmentation.

    Args:
        bce_weight: Weight for the Binary Cross-Entropy component (default 1.0).
        dice_weight: Weight for the Soft Dice component (default 1.0).
        smooth: Smoothing constant for Dice to avoid division by zero (default 1.0).
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(
        self,
        pred_logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked BCE + Soft Dice loss.

        Args:
            pred_logits: Raw prediction logits of shape (B, T, 1, H, W).
            target: Ground truth binary pattern mask of shape (B, T, 1, H, W).
            mask: Binary validity mask of shape (B, T, 1, H, W).

        Returns:
            Scalar loss tensor.
        """
        _validate_pattern_shapes(pred_logits, target, mask)

        num_valid = mask.sum()
        if num_valid == 0:
            # Issue 13 fix: stay in the computation graph so backward() is safe.
            return (pred_logits * 0.0).sum()

        # 1. Masked BCE Loss
        bce = F.binary_cross_entropy_with_logits(pred_logits, target, reduction="none")
        masked_bce = bce * mask
        bce_loss = masked_bce.sum() / num_valid

        # 2. Masked Soft Dice Loss (computed per sample, then averaged).
        # Bug 6 fix: previously flattened the entire batch into a single vector,
        # which dilutes gradient signal from high-convection samples when
        # sparse-convection samples dominate the batch. Computing per-sample Dice
        # and averaging gives each event equal weight in the loss.
        pred_prob = torch.sigmoid(pred_logits)
        B = pred_prob.shape[0]
        pred_flat = (pred_prob * mask).reshape(B, -1)      # (B, T*H*W)
        target_flat = (target * mask).reshape(B, -1)       # (B, T*H*W)

        intersection = (pred_flat * target_flat).sum(dim=1)           # (B,)
        dice_per = (2.0 * intersection + self.smooth) / (
            pred_flat.sum(dim=1) + target_flat.sum(dim=1) + self.smooth
        )                                                              # (B,)
        dice_loss = (1.0 - dice_per).mean()

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class CombinedLoss(nn.Module):
    """Combined multitask loss for forecasting, auxiliary pattern segmentation,
    and optional spatial Gaussian KL divergence.

    Supports:
    1. Auxiliary pattern mode: total += pattern_weight * L_pattern.
    2. Probabilistic mode: total += kl_weight * L_kl.
    3. Baseline mode: if pred_pattern is None and no latents, computes forecast loss only.

    Args:
        forecast_weight: Weight for forecast loss (default 1.0).
        pattern_weight: Weight for pattern loss (default 0.5).
        kl_weight: Default weight for KL divergence (default 0.0).
        smooth: Smoothing constant for Dice loss (default 1.0).
    """

    def __init__(
        self,
        forecast_weight: float = 1.0,
        pattern_weight: float = 0.5,
        kl_weight: float = 0.0,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.forecast_loss = MaskedMAELoss()
        self.pattern_loss = MaskedBCEDiceLoss(smooth=smooth)
        self.kl_loss = SpatialKLLoss()
        self.forecast_weight = forecast_weight
        self.pattern_weight = pattern_weight
        self.kl_weight = kl_weight

    def forward(
        self,
        pred_vil: torch.Tensor,
        target_vil: torch.Tensor,
        pred_pattern: torch.Tensor | None,
        target_pattern: torch.Tensor | None,
        mask: torch.Tensor,
        latent_mu: torch.Tensor | None = None,
        latent_logvar: torch.Tensor | None = None,
        kl_weight: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute combined loss.

        Args:
            pred_vil: Predicted VIL tensor of shape (B, T, 1, H, W).
            target_vil: Ground truth VIL tensor of shape (B, T, 1, H, W).
            pred_pattern: Predicted pattern logits (B, T, 1, H, W) or None for baseline.
            target_pattern: Ground truth pattern mask (B, T, 1, H, W) or None for baseline.
            mask: Binary validity mask of shape (B, T, 1, H, W).
            latent_mu: Optional spatial latent mean tensor of shape (B, T, C_z, H/4, W/4).
            latent_logvar: Optional spatial latent logvar tensor of shape (B, T, C_z, H/4, W/4).
            kl_weight: Optional dynamic KL weight override (for beta-annealing).

        Returns:
            Dictionary containing 'total', 'forecast', 'pattern', and 'kl' scalar losses.
        """
        l_forecast = self.forecast_loss(pred_vil, target_vil, mask)
        total = self.forecast_weight * l_forecast

        if pred_pattern is not None:
            if target_pattern is None:
                raise ValueError("target_pattern must be provided when pred_pattern is provided.")
            l_pattern = self.pattern_loss(pred_pattern, target_pattern, mask)
            total = total + self.pattern_weight * l_pattern
        else:
            l_pattern = torch.tensor(0.0, device=pred_vil.device, dtype=pred_vil.dtype)

        active_kl_weight = kl_weight if kl_weight is not None else self.kl_weight
        if latent_mu is not None and latent_logvar is not None and active_kl_weight > 0.0:
            l_kl = self.kl_loss(latent_mu, latent_logvar)
            total = total + active_kl_weight * l_kl
        else:
            l_kl = torch.tensor(0.0, device=pred_vil.device, dtype=pred_vil.dtype)

        return {
            "total": total,
            "forecast": l_forecast,
            "pattern": l_pattern,
            "kl": l_kl,
        }
