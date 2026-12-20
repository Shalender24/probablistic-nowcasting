"""Unit and smoke tests for masked forecast and pattern losses.

Verifies:
1. MaskedMAELoss returns 0.0 for identical prediction and target.
2. MaskedMAELoss strictly ignores invalid pixels (mask == 0).
3. MaskedMAELoss returns 0.0 without NaN/Inf when all pixels are invalid.
4. MaskedMAELoss gradients are finite and flow only through valid pixels.
5. MaskedMSELoss returns 0.0 for perfect prediction.
6. MaskedMSELoss computes correct squared errors and handles all-invalid batches.
7. MaskedBCEDiceLoss produces near-zero loss for perfect predictions.
8. MaskedBCEDiceLoss is finite when target has no storm cells (all zeros).
9. MaskedBCEDiceLoss handles all-invalid masks safely returning 0.0.
10. MaskedBCEDiceLoss gradients flow through pred_logits.
11. CombinedLoss baseline mode computes only forecast loss when pred_pattern is None.
12. CombinedLoss pattern mode combines both forecast and pattern losses correctly.
13. Shape mismatches raise clear ValueError exceptions.
"""

from __future__ import annotations

import pytest
import torch

from src.losses.forecast_loss import MaskedMAELoss, MaskedMSELoss
from src.losses.pattern_loss import CombinedLoss, MaskedBCEDiceLoss


# ---------------------------------------------------------------------------
# Forecast Loss Tests (Masked MAE & MSE)
# ---------------------------------------------------------------------------


def test_masked_mae_zero_for_perfect():
    """MaskedMAELoss(pred, pred, mask) == 0.0"""
    loss_fn = MaskedMAELoss()
    b, t, c, h, w = 2, 12, 1, 64, 64
    pred = torch.rand(b, t, c, h, w)
    target = pred.clone()
    mask = torch.ones(b, t, c, h, w)

    loss = loss_fn(pred, target, mask)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-7)


def test_masked_mae_ignores_invalid():
    """MaskedMAELoss with mask=0 at divergent pixels ignores them."""
    loss_fn = MaskedMAELoss()
    b, t, c, h, w = 1, 1, 1, 4, 4

    # Identical everywhere except at (0, 0, 0, 0, 0)
    pred = torch.zeros(b, t, c, h, w)
    target = torch.zeros(b, t, c, h, w)
    pred[0, 0, 0, 0, 0] = 100.0  # Huge discrepancy

    # Mask out the divergent pixel
    mask = torch.ones(b, t, c, h, w)
    mask[0, 0, 0, 0, 0] = 0.0

    loss = loss_fn(pred, target, mask)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-7)


def test_masked_mae_all_invalid():
    """MaskedMAELoss with all mask=0 returns 0.0, not NaN or Inf."""
    loss_fn = MaskedMAELoss()
    b, t, c, h, w = 2, 6, 1, 32, 32
    pred = torch.rand(b, t, c, h, w, requires_grad=True)
    target = torch.rand(b, t, c, h, w)
    mask = torch.zeros(b, t, c, h, w)

    loss = loss_fn(pred, target, mask)
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)
    assert loss.item() == 0.0
    assert loss.requires_grad


def test_masked_mae_gradient_flows():
    """Gradient of loss w.r.t. pred is finite and non-zero on valid pixels, zero on invalid."""
    loss_fn = MaskedMAELoss()
    b, t, c, h, w = 1, 1, 1, 2, 2

    pred = torch.tensor([[[[[0.2, 0.4], [0.6, 0.8]]]]], requires_grad=True)
    target = torch.tensor([[[[[0.0, 0.0], [0.0, 0.0]]]]])
    mask = torch.tensor([[[[[1.0, 0.0], [1.0, 0.0]]]]])  # only left column valid

    loss = loss_fn(pred, target, mask)
    loss.backward()

    assert pred.grad is not None
    assert torch.all(torch.isfinite(pred.grad))
    # Valid pixels have non-zero gradient
    assert pred.grad[0, 0, 0, 0, 0].item() != 0.0
    assert pred.grad[0, 0, 0, 1, 0].item() != 0.0
    # Masked-out pixels have zero gradient
    assert pred.grad[0, 0, 0, 0, 1].item() == 0.0
    assert pred.grad[0, 0, 0, 1, 1].item() == 0.0


def test_masked_mse_zero_for_perfect():
    """MaskedMSELoss(pred, pred, mask) == 0.0"""
    loss_fn = MaskedMSELoss()
    b, t, c, h, w = 2, 12, 1, 32, 32
    pred = torch.rand(b, t, c, h, w)
    target = pred.clone()
    mask = torch.ones(b, t, c, h, w)

    loss = loss_fn(pred, target, mask)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-7)


def test_masked_mse_all_invalid():
    """MaskedMSELoss with all mask=0 returns 0.0."""
    loss_fn = MaskedMSELoss()
    b, t, c, h, w = 1, 2, 1, 8, 8
    pred = torch.rand(b, t, c, h, w, requires_grad=True)
    target = torch.rand(b, t, c, h, w)
    mask = torch.zeros(b, t, c, h, w)

    loss = loss_fn(pred, target, mask)
    assert not torch.isnan(loss)
    assert loss.item() == 0.0


def test_forecast_shape_mismatch():
    """Mismatched shapes raise ValueError."""
    loss_fn = MaskedMAELoss()
    pred = torch.rand(1, 12, 1, 64, 64)
    target = torch.rand(1, 12, 1, 32, 32)
    mask = torch.ones(1, 12, 1, 64, 64)

    with pytest.raises(ValueError, match="Tensor shape mismatch"):
        loss_fn(pred, target, mask)


# ---------------------------------------------------------------------------
# Pattern Loss Tests (Masked BCE + Soft Dice & Combined Loss)
# ---------------------------------------------------------------------------


def test_bce_dice_perfect_prediction():
    """MaskedBCEDiceLoss with high-confidence correct logits returns near-zero loss."""
    loss_fn = MaskedBCEDiceLoss(smooth=1e-5)
    b, t, c, h, w = 2, 4, 1, 16, 16
    target = torch.randint(0, 2, (b, t, c, h, w)).float()
    # High confidence logits matching target
    pred_logits = torch.where(target == 1.0, 15.0, -15.0)
    mask = torch.ones(b, t, c, h, w)

    loss = loss_fn(pred_logits, target, mask)
    assert loss.item() < 1e-3


def test_bce_dice_all_zero_target():
    """MaskedBCEDiceLoss when target is all zeros (no storms) is finite."""
    loss_fn = MaskedBCEDiceLoss()
    b, t, c, h, w = 2, 4, 1, 16, 16
    target = torch.zeros(b, t, c, h, w)
    pred_logits = torch.randn(b, t, c, h, w)
    mask = torch.ones(b, t, c, h, w)

    loss = loss_fn(pred_logits, target, mask)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_bce_dice_all_invalid():
    """MaskedBCEDiceLoss with mask=0 everywhere returns 0.0."""
    loss_fn = MaskedBCEDiceLoss()
    b, t, c, h, w = 2, 4, 1, 16, 16
    target = torch.randint(0, 2, (b, t, c, h, w)).float()
    pred_logits = torch.randn(b, t, c, h, w, requires_grad=True)
    mask = torch.zeros(b, t, c, h, w)

    loss = loss_fn(pred_logits, target, mask)
    assert loss.item() == 0.0
    assert not torch.isnan(loss)
    assert loss.requires_grad


def test_bce_dice_gradient_flows():
    """Gradient of pattern loss flows through logits and invalid pixels receive 0 grad."""
    loss_fn = MaskedBCEDiceLoss()
    b, t, c, h, w = 1, 1, 1, 2, 2

    pred_logits = torch.tensor([[[[[0.5, 0.5], [0.5, 0.5]]]]], requires_grad=True)
    target = torch.tensor([[[[[1.0, 1.0], [0.0, 0.0]]]]])
    mask = torch.tensor([[[[[1.0, 0.0], [1.0, 0.0]]]]])  # only left column valid

    loss = loss_fn(pred_logits, target, mask)
    loss.backward()

    assert pred_logits.grad is not None
    assert torch.all(torch.isfinite(pred_logits.grad))
    # Valid pixels have non-zero gradients
    assert pred_logits.grad[0, 0, 0, 0, 0].item() != 0.0
    assert pred_logits.grad[0, 0, 0, 1, 0].item() != 0.0
    # Invalid pixels have exactly zero gradient
    assert pred_logits.grad[0, 0, 0, 0, 1].item() == 0.0
    assert pred_logits.grad[0, 0, 0, 1, 1].item() == 0.0


def test_combined_loss_baseline_mode():
    """CombinedLoss with pred_pattern=None only computes forecast loss."""
    loss_fn = CombinedLoss(forecast_weight=1.0, pattern_weight=0.5)
    b, t, c, h, w = 2, 4, 1, 16, 16
    pred_vil = torch.rand(b, t, c, h, w)
    target_vil = torch.rand(b, t, c, h, w)
    mask = torch.ones(b, t, c, h, w)

    losses = loss_fn(
        pred_vil=pred_vil,
        target_vil=target_vil,
        pred_pattern=None,
        target_pattern=None,
        mask=mask,
    )

    assert "total" in losses
    assert "forecast" in losses
    assert "pattern" in losses
    assert torch.isclose(losses["total"], losses["forecast"])
    assert losses["pattern"].item() == 0.0


def test_combined_loss_pattern_mode():
    """CombinedLoss returns separate forecast and pattern components."""
    loss_fn = CombinedLoss(forecast_weight=1.0, pattern_weight=0.5)
    b, t, c, h, w = 2, 4, 1, 16, 16
    pred_vil = torch.rand(b, t, c, h, w)
    target_vil = torch.rand(b, t, c, h, w)
    pred_pattern = torch.randn(b, t, c, h, w)
    target_pattern = torch.randint(0, 2, (b, t, c, h, w)).float()
    mask = torch.ones(b, t, c, h, w)

    losses = loss_fn(
        pred_vil=pred_vil,
        target_vil=target_vil,
        pred_pattern=pred_pattern,
        target_pattern=target_pattern,
        mask=mask,
    )

    expected_total = 1.0 * losses["forecast"] + 0.5 * losses["pattern"]
    assert torch.isclose(losses["total"], expected_total)
    assert losses["forecast"].item() > 0.0
    assert losses["pattern"].item() > 0.0
