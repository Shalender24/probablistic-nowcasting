"""Differentiable forecast loss functions for normalized VIL nowcasting.

Ensures that invalid (sentinel-derived) pixels are completely masked out
and have zero contribution to gradients or loss values.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _validate_forecast_shapes(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> None:
    """Validate that pred, target, and mask have identical shapes."""
    if pred.shape != target.shape or pred.shape != mask.shape:
        raise ValueError(
            f"Tensor shape mismatch: pred {pred.shape}, target {target.shape}, "
            f"and mask {mask.shape} must have identical dimensions."
        )


class MaskedMAELoss(nn.Module):
    """Masked Mean Absolute Error loss.

    Computes MAE strictly over valid pixels (mask == 1.0).
    If a batch has zero valid pixels, returns 0.0 while preserving gradient tracking.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked MAE.

        Args:
            pred: Predicted VIL tensor of shape (B, T, 1, H, W).
            target: Ground truth VIL tensor of shape (B, T, 1, H, W).
            mask: Binary validity mask of shape (B, T, 1, H, W), where 1.0 = valid.

        Returns:
            Scalar loss tensor.
        """
        _validate_forecast_shapes(pred, target, mask)

        diff = torch.abs(pred - target)
        masked_diff = diff * mask
        num_valid = mask.sum()

        if num_valid > 0:
            return masked_diff.sum() / num_valid
        # Issue 13 fix: instead of creating a detached leaf tensor with requires_grad=True
        # (which is not part of the computation graph and produces zero gradients silently),
        # multiply pred by zero so the result stays in the graph and backward() is safe.
        return (pred * 0.0).sum()


class MaskedMSELoss(nn.Module):
    """Masked Mean Squared Error loss.

    Computes MSE strictly over valid pixels (mask == 1.0).
    If a batch has zero valid pixels, returns 0.0 while preserving gradient tracking.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked MSE.

        Args:
            pred: Predicted VIL tensor of shape (B, T, 1, H, W).
            target: Ground truth VIL tensor of shape (B, T, 1, H, W).
            mask: Binary validity mask of shape (B, T, 1, H, W), where 1.0 = valid.

        Returns:
            Scalar loss tensor.
        """
        _validate_forecast_shapes(pred, target, mask)

        diff = (pred - target) ** 2
        masked_diff = diff * mask
        num_valid = mask.sum()

        if num_valid > 0:
            return masked_diff.sum() / num_valid
        # Issue 13 fix: instead of creating a detached leaf tensor with requires_grad=True
        # (which is not part of the computation graph and produces zero gradients silently),
        # multiply pred by zero so the result stays in the graph and backward() is safe.
        return (pred * 0.0).sum()


class SpatialKLLoss(nn.Module):
    """Kullback-Leibler divergence loss for spatial Gaussian latent variables.

    Computes analytical KL divergence from standard normal prior N(0, I):
        D_KL( N(mu, sigma^2) || N(0, I) ) = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    averaged over spatial, channel, and batch dimensions.

    Args:
        reduction: 'mean' or 'sum'. Default: 'mean'.
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> torch.Tensor:
        """Compute spatial KL divergence.

        Args:
            mu: Mean tensor of shape (B, T, C_z, H, W).
            logvar: Log-variance tensor of shape (B, T, C_z, H, W).

        Returns:
            Scalar KL loss tensor.
        """
        if mu.shape != logvar.shape:
            raise ValueError(
                f"Shape mismatch: mu {mu.shape} and logvar {logvar.shape} must have identical dimensions."
            )

        # -0.5 * (1 + logvar - mu^2 - exp(logvar))
        kl_element = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())

        if self.reduction == "mean":
            return kl_element.mean()
        elif self.reduction == "sum":
            return kl_element.sum()
        return kl_element
