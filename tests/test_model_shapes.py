"""Unit tests for model architecture: ConvLSTMCell, SpatialEncoder, SpatialDecoder,
ConvLSTMForecaster, PersistenceModel, and build_model.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.models.convlstm_cell import ConvLSTMCell
from src.models.forecaster import (
    ConvLSTMForecaster,
    PersistenceModel,
    SpatialDecoder,
    SpatialEncoder,
    build_model,
)


def test_convlstm_cell_shape() -> None:
    """ConvLSTMCell preserves spatial dimensions and outputs correct hidden channels."""
    cell = ConvLSTMCell(in_channels=1, hidden_channels=64, kernel_size=3)
    x = torch.randn(2, 1, 64, 64)
    h, c = cell(x)

    assert h.shape == (2, 64, 64, 64)
    assert c.shape == (2, 64, 64, 64)


def test_convlstm_cell_zero_init() -> None:
    """ConvLSTMCell with prev_state=None initializes zero states on the same device/dtype."""
    cell = ConvLSTMCell(in_channels=16, hidden_channels=32, kernel_size=3)
    x = torch.randn(2, 16, 32, 32)
    h, c = cell(x, prev_state=None)

    assert h.device == x.device
    assert c.device == x.device
    assert torch.isfinite(h).all()
    assert torch.isfinite(c).all()


def test_spatial_encoder_shape() -> None:
    """SpatialEncoder downsamples spatial resolution by 4x and expands channels."""
    encoder = SpatialEncoder(in_channels=1, base_channels=32)
    x = torch.randn(2, 1, 256, 256)
    out = encoder(x)

    # 256 / 4 = 64; base_channels * 2 = 64
    assert out.shape == (2, 64, 64, 64)


def test_spatial_decoder_shape() -> None:
    """SpatialDecoder upsamples spatial resolution by 4x to target out_channels."""
    decoder = SpatialDecoder(in_channels=64, out_channels=1, apply_sigmoid=True)
    x = torch.randn(2, 64, 64, 64)
    out = decoder(x)

    # 64 * 4 = 256
    assert out.shape == (2, 1, 256, 256)


def test_forecaster_baseline_shape() -> None:
    """E1 model (use_pattern_branch=False) accepts (B, 12, 1, H, W) and outputs pred_vil."""
    model = ConvLSTMForecaster(
        in_channels=1,
        hidden_dims=[32, 32],
        kernel_size=3,
        input_frames=12,
        forecast_frames=12,
        use_pattern_branch=False,
    )
    model.eval()
    x = torch.randn(2, 12, 1, 64, 64)
    with torch.no_grad():
        out = model(x)

    assert "pred_vil" in out
    assert out["pred_vil"].shape == (2, 12, 1, 64, 64)
    assert "pred_pattern" not in out


def test_forecaster_pattern_shape() -> None:
    """E2 model (use_pattern_branch=True) outputs both pred_vil and pred_pattern."""
    model = ConvLSTMForecaster(
        in_channels=1,
        hidden_dims=[32, 32],
        kernel_size=3,
        input_frames=12,
        forecast_frames=12,
        use_pattern_branch=True,
    )
    model.eval()
    x = torch.randn(2, 12, 1, 64, 64)
    with torch.no_grad():
        out = model(x)

    assert "pred_vil" in out
    assert "pred_pattern" in out
    assert out["pred_vil"].shape == (2, 12, 1, 64, 64)
    assert out["pred_pattern"].shape == (2, 12, 1, 64, 64)


def test_forecaster_no_pattern_key_baseline() -> None:
    """E1 baseline explicitly omits 'pred_pattern' key."""
    model = ConvLSTMForecaster(
        in_channels=1,
        hidden_dims=[32],
        kernel_size=3,
        input_frames=4,
        forecast_frames=4,
        use_pattern_branch=False,
    )
    model.eval()
    x = torch.randn(1, 4, 1, 32, 32)
    with torch.no_grad():
        out = model(x)

    assert "pred_pattern" not in out
    assert set(out.keys()) == {"pred_vil"}


def test_persistence_shape() -> None:
    """PersistenceModel (E0) repeats last frame for all forecast steps."""
    model = PersistenceModel(forecast_frames=12)
    x = torch.randn(2, 12, 1, 64, 64)
    out = model(x)

    assert "pred_vil" in out
    assert out["pred_vil"].shape == (2, 12, 1, 64, 64)
    # Check that every forecast step is identical to the last input frame
    for t in range(12):
        assert torch.allclose(out["pred_vil"][:, t], x[:, -1])


def test_forecaster_output_range() -> None:
    """pred_vil must strictly lie within [0, 1] due to sigmoid activation."""
    model = ConvLSTMForecaster(
        in_channels=1,
        hidden_dims=[32],
        kernel_size=3,
        input_frames=2,
        forecast_frames=2,
        use_pattern_branch=True,
    )
    model.eval()
    x = torch.randn(2, 2, 1, 32, 32)
    with torch.no_grad():
        out = model(x)

    assert (out["pred_vil"] >= 0.0).all()
    assert (out["pred_vil"] <= 1.0).all()


def test_forecaster_pattern_logits_unconstrained() -> None:
    """Pattern head produces unconstrained raw logits (can be negative or positive)."""
    model = ConvLSTMForecaster(
        in_channels=1,
        hidden_dims=[32],
        kernel_size=3,
        input_frames=2,
        forecast_frames=2,
        use_pattern_branch=True,
    )
    model.eval()
    x = torch.randn(2, 2, 1, 32, 32)
    with torch.no_grad():
        out = model(x)

    # Pattern logits are unconstrained before sigmoid
    pattern_logits = out["pred_pattern"]
    assert pattern_logits.dtype == torch.float32
    assert torch.isfinite(pattern_logits).all()


def test_forecaster_no_nan() -> None:
    """Outputs must have no NaNs or Infs for random, all-zero, and all-one inputs."""
    model = ConvLSTMForecaster(
        in_channels=1,
        hidden_dims=[32],
        kernel_size=3,
        input_frames=2,
        forecast_frames=2,
        use_pattern_branch=True,
    )
    model.eval()

    inputs = [
        torch.randn(1, 2, 1, 32, 32),
        torch.zeros(1, 2, 1, 32, 32),
        torch.ones(1, 2, 1, 32, 32),
    ]

    for inp in inputs:
        with torch.no_grad():
            out = model(inp)
        assert torch.isfinite(out["pred_vil"]).all()
        assert torch.isfinite(out["pred_pattern"]).all()


def test_forecaster_gradient_flow() -> None:
    """All parameters must receive finite gradients during backprop."""
    model = ConvLSTMForecaster(
        in_channels=1,
        hidden_dims=[32, 32],
        kernel_size=3,
        input_frames=2,
        forecast_frames=2,
        use_pattern_branch=True,
    )
    model.train()

    x = torch.randn(2, 2, 1, 32, 32, requires_grad=False)
    out = model(x)
    loss = out["pred_vil"].sum() + out["pred_pattern"].sum()
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has no gradient."
            assert torch.isfinite(param.grad).all(), f"Parameter {name} has non-finite gradient."


def test_forecaster_overfit_single_sample() -> None:
    """Model must overfit a single training sample (loss drops > 50% in 100 steps)."""
    torch.manual_seed(42)
    model = ConvLSTMForecaster(
        in_channels=1,
        hidden_dims=[32, 32],
        kernel_size=3,
        input_frames=4,
        forecast_frames=4,
        use_pattern_branch=False,
    )
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    # Create a structured spatial patch representing a weather pattern
    x = torch.zeros(2, 4, 1, 32, 32)
    x[:, :, :, 10:20, 10:20] = 0.8
    target = torch.zeros(2, 4, 1, 32, 32)
    target[:, :, :, 12:22, 12:22] = 0.8

    initial_loss: float = 0.0
    final_loss: float = 0.0

    for step in range(100):
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out["pred_vil"], target)
        loss.backward()
        optimizer.step()

        if step == 0:
            initial_loss = loss.item()
        final_loss = loss.item()

    assert final_loss < initial_loss * 0.5, (
        f"Loss did not drop by >= 50%. Initial: {initial_loss:.4f}, Final: {final_loss:.4f}"
    )


def test_model_parameter_count() -> None:
    """Verify total parameters with base config is ~1.8M params (within 1.5M - 2.2M)."""
    model = ConvLSTMForecaster(
        in_channels=1,
        hidden_dims=[64, 64, 64],
        kernel_size=3,
        input_frames=12,
        forecast_frames=12,
        use_pattern_branch=True,
    )
    total_params = sum(p.numel() for p in model.parameters())
    # Should be around 1.8M params
    assert 1_500_000 <= total_params <= 2_200_000, (
        f"Parameter count {total_params} out of expected range ~1.8M"
    )


def test_build_model_factory() -> None:
    """build_model factory accurately constructs models from config dictionaries."""
    e1_cfg = {
        "model": {
            "name": "ConvLSTMForecaster",
            "in_channels": 1,
            "hidden_dims": [64, 64, 64],
            "kernel_size": [3, 3],
            "input_frames": 12,
            "forecast_frames": 12,
            "use_pattern_branch": False,
        }
    }
    model_e1 = build_model(e1_cfg)
    assert isinstance(model_e1, ConvLSTMForecaster)
    assert not model_e1.use_pattern_branch

    e2_cfg = {
        "model": {
            "name": "PatternAwareForecaster",
            "in_channels": 1,
            "hidden_dims": [64, 64, 64],
            "kernel_size": 3,
            "input_frames": 12,
            "forecast_frames": 12,
            "use_pattern_branch": True,
        }
    }
    model_e2 = build_model(e2_cfg)
    assert isinstance(model_e2, ConvLSTMForecaster)
    assert model_e2.use_pattern_branch

    p_cfg = {
        "model": {
            "name": "PersistenceModel",
            "forecast_frames": 12,
        }
    }
    model_p = build_model(p_cfg)
    assert isinstance(model_p, PersistenceModel)
