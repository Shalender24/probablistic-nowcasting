"""Multi-Objective Loss Engine for Probabilistic Earthformer.

Includes:
  1. Masked MAE loss (ignoring invalid sentinel values 255).
  2. Soft Dice Loss for Convective Storm Core Pattern Supervision.
  3. Analytical Gaussian KL Divergence with Annealing schedule.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SoftDiceLoss(nn.Module):
    """Soft Dice Loss for Convective Storm Core binary masks."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        pred_prob: torch.Tensor,
        target_mask: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Args:
            pred_prob: Predicted probability map in [0, 1].
            target_mask: Ground truth binary mask (0 or 1).
            valid_mask: Optional mask of valid pixels (1 valid, 0 invalid).
        """
        if valid_mask is not None:
            pred_prob = pred_prob * valid_mask
            target_mask = target_mask * valid_mask

        intersection = 2.0 * torch.sum(pred_prob * target_mask) + self.smooth
        denominator = torch.sum(pred_prob) + torch.sum(target_mask) + self.smooth
        return 1.0 - (intersection / denominator)


class EarthformerCVAELoss(nn.Module):
    """Combined Multi-Objective Loss with Dynamic KL Annealing."""

    def __init__(
        self,
        lambda_pattern: float = 0.5,
        beta_kl_target: float = 0.001,
        kl_warmup_epochs: int = 10,
    ) -> None:
        super().__init__()
        self.lambda_pattern = lambda_pattern
        self.beta_kl_target = beta_kl_target
        self.kl_warmup_epochs = kl_warmup_epochs
        self.dice_loss = SoftDiceLoss()

    def get_kl_weight(self, current_epoch: int) -> float:
        """Linear KL annealing schedule to prevent posterior collapse."""
        if self.kl_warmup_epochs <= 0:
            return self.beta_kl_target
        factor = min(1.0, float(current_epoch) / float(self.kl_warmup_epochs))
        return self.beta_kl_target * factor

    def forward(
        self,
        pred_dict: dict[str, torch.Tensor],
        target_y: torch.Tensor,
        target_pattern: torch.Tensor,
        valid_mask: torch.Tensor,
        current_epoch: int = 1,
    ) -> dict[str, torch.Tensor]:
        """Args:
            pred_dict: Dictionary from EarthformerProbabilistic forward pass.
            target_y: Normalized target VIL frames (B, T, 1, H, W).
            target_pattern: Ground truth convective pattern mask (B, T, 1, H, W).
            valid_mask: Valid pixel binary mask (B, T, 1, H, W).
            current_epoch: Current epoch for KL annealing weight computation.

        Returns:
            Dictionary of losses: 'total_loss', 'forecast_loss', 'pattern_loss', 'kl_loss', 'kl_weight'.
        """
        pred_forecast = pred_dict["forecast"]
        pred_pattern = pred_dict["pattern_mask"]
        mu_q = pred_dict["mu"]
        logvar_q = pred_dict["logvar"]
        mu_p = pred_dict["prior_mu"]
        logvar_p = pred_dict["prior_logvar"]

        # 1. Masked MAE Forecast Loss
        abs_diff = torch.abs(pred_forecast - target_y) * valid_mask
        forecast_loss = abs_diff.sum() / torch.clamp(valid_mask.sum(), min=1.0)

        # 2. Convective Pattern Dice Loss
        if self.lambda_pattern > 0.0 and pred_pattern is not None:
            pattern_loss = self.dice_loss(pred_pattern, target_pattern, valid_mask)
        else:
            pattern_loss = torch.tensor(0.0, device=target_y.device)

        # 3. Gaussian KL Divergence D_KL(q(z|X, Y) || p(z|X))
        if mu_q is not None and logvar_q is not None and mu_p is not None and logvar_p is not None:
            var_q = torch.exp(logvar_q)
            var_p = torch.exp(logvar_p)
            kl_element = logvar_p - logvar_q + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0
            kl_loss = 0.5 * torch.mean(kl_element)
            beta_kl = self.get_kl_weight(current_epoch)
        else:
            kl_loss = torch.tensor(0.0, device=target_y.device)
            beta_kl = 0.0

        # 4. Total Loss
        total_loss = forecast_loss + (self.lambda_pattern * pattern_loss) + (beta_kl * kl_loss)

        return {
            "total_loss": total_loss,
            "forecast_loss": forecast_loss,
            "pattern_loss": pattern_loss,
            "kl_loss": kl_loss,
            "kl_weight": torch.tensor(beta_kl, device=total_loss.device),
        }
