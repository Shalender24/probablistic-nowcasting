"""Loss functions for masked forecasting and pattern segmentation."""

from src.losses.forecast_loss import MaskedMAELoss, MaskedMSELoss, SpatialKLLoss
from src.losses.pattern_loss import CombinedLoss, MaskedBCEDiceLoss

__all__ = [
    "MaskedMAELoss",
    "MaskedMSELoss",
    "SpatialKLLoss",
    "MaskedBCEDiceLoss",
    "CombinedLoss",
]
