"""Unit tests for the Probabilistic Gaussian Latent Head and ConvLSTM Forecaster."""

from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn
import pytest

from src.models.forecaster import (
    ConvLSTMForecaster,
    GaussianLatentHead,
    build_model,
)
from src.losses.forecast_loss import SpatialKLLoss
from src.losses.pattern_loss import CombinedLoss
from src.train import train_pipeline
from src.utils.config import load_config


def test_gaussian_latent_head_shapes() -> None:
    """GaussianLatentHead outputs z, mu, logvar with matching spatial latent shapes."""
    head = GaussianLatentHead(in_channels=64, latent_channels=16)
    h = torch.randn(2, 64, 32, 32)
    z, mu, logvar = head(h, sample_noise=True)

    assert z.shape == (2, 16, 32, 32)
    assert mu.shape == (2, 16, 32, 32)
    assert logvar.shape == (2, 16, 32, 32)


def test_gaussian_latent_head_noise_sampling() -> None:
    """Stochastic mode generates non-identical samples, while deterministic mode equals mu."""
    head = GaussianLatentHead(in_channels=32, latent_channels=8)
    h = torch.randn(2, 32, 16, 16)

    # Deterministic mode returns mu exactly
    z_det, mu, _ = head(h, sample_noise=False)
    assert torch.allclose(z_det, mu)

    # Stochastic mode generates distinct realizations across draws
    torch.manual_seed(42)
    z_sample1, _, _ = head(h, sample_noise=True)
    z_sample2, _, _ = head(h, sample_noise=True)
    assert not torch.allclose(z_sample1, z_sample2)


def test_gaussian_latent_head_gradients() -> None:
    """Gradients flow back through both mu and logvar via reparameterization."""
    head = GaussianLatentHead(in_channels=32, latent_channels=8)
    h = torch.randn(2, 32, 16, 16, requires_grad=True)
    z, mu, logvar = head(h, sample_noise=True)

    loss = z.sum()
    loss.backward()

    assert h.grad is not None
    assert torch.all(torch.isfinite(h.grad))
    assert head.conv_mu.weight.grad is not None
    assert head.conv_logvar.weight.grad is not None


def test_probabilistic_forecaster_forward() -> None:
    """Probabilistic ConvLSTMForecaster returns pred_vil, latent_mu, and latent_logvar."""
    model = ConvLSTMForecaster(
        in_channels=1,
        hidden_dims=[32, 32],
        kernel_size=3,
        input_frames=4,
        forecast_frames=4,
        use_pattern_branch=True,
        use_probabilistic=True,
        latent_channels=8,
    )
    model.eval()
    x = torch.randn(2, 4, 1, 32, 32)

    with torch.no_grad():
        out = model(x, sample_noise=True)

    assert "pred_vil" in out
    assert "pred_pattern" in out
    assert "latent_mu" in out
    assert "latent_logvar" in out

    assert out["pred_vil"].shape == (2, 4, 1, 32, 32)
    assert out["pred_pattern"].shape == (2, 4, 1, 32, 32)
    # Spatial resolution downsampled 4x: 32 / 4 = 8
    assert out["latent_mu"].shape == (2, 4, 8, 8, 8)
    assert out["latent_logvar"].shape == (2, 4, 8, 8, 8)


def test_probabilistic_forecaster_sample_ensemble() -> None:
    """sample_ensemble produces (B, num_samples, T_out, 1, H, W) with positive ensemble variance."""
    model = ConvLSTMForecaster(
        in_channels=1,
        hidden_dims=[32, 32],
        kernel_size=3,
        input_frames=3,
        forecast_frames=3,
        use_probabilistic=True,
        latent_channels=8,
    )
    model.eval()
    x = torch.randn(2, 3, 1, 32, 32)

    with torch.no_grad():
        ensemble = model.sample_ensemble(x, num_samples=4)

    assert ensemble.shape == (2, 4, 3, 1, 32, 32)
    # Variance across the 4 ensemble members should be non-zero
    spread = ensemble.std(dim=1)
    assert spread.mean().item() > 0.0


def test_spatial_kl_loss() -> None:
    """SpatialKLLoss evaluates to 0.0 for standard normal distribution N(0, I)."""
    kl_fn = SpatialKLLoss(reduction="mean")
    b, t, c, h, w = 2, 4, 8, 16, 16

    # When mu=0 and logvar=0 (sigma^2 = 1), KL divergence to N(0, I) is 0
    mu = torch.zeros(b, t, c, h, w)
    logvar = torch.zeros(b, t, c, h, w)
    loss = kl_fn(mu, logvar)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-7)

    # When mu != 0, KL divergence must be strictly positive
    mu_shifted = torch.ones(b, t, c, h, w)
    loss_shifted = kl_fn(mu_shifted, logvar)
    assert loss_shifted.item() > 0.0


def test_combined_loss_probabilistic() -> None:
    """CombinedLoss incorporates KL divergence when latent parameters and kl_weight are provided."""
    criterion = CombinedLoss(
        forecast_weight=1.0,
        pattern_weight=0.5,
        kl_weight=0.01,
    )
    b, t, c, h, w = 2, 4, 1, 16, 16
    pred_vil = torch.rand(b, t, c, h, w)
    target_vil = torch.rand(b, t, c, h, w)
    mask = torch.ones(b, t, c, h, w)

    mu = torch.ones(b, t, 8, 4, 4)
    logvar = torch.zeros(b, t, 8, 4, 4)

    losses = criterion(
        pred_vil=pred_vil,
        target_vil=target_vil,
        pred_pattern=None,
        target_pattern=None,
        mask=mask,
        latent_mu=mu,
        latent_logvar=logvar,
        kl_weight=0.01,
    )

    assert "total" in losses
    assert "forecast" in losses
    assert "kl" in losses
    assert losses["kl"].item() > 0.0
    expected_total = losses["forecast"] + 0.01 * losses["kl"]
    assert torch.isclose(losses["total"], expected_total)


def test_build_model_probabilistic() -> None:
    """build_model instantiates ConvLSTMForecaster with use_probabilistic=True."""
    cfg = {
        "model": {
            "name": "ProbabilisticPatternForecaster",
            "hidden_dims": [32, 32],
            "input_frames": 6,
            "forecast_frames": 6,
            "latent_channels": 8,
        }
    }
    model = build_model(cfg)
    assert isinstance(model, ConvLSTMForecaster)
    assert model.use_probabilistic is True
    assert model.use_pattern_branch is True
    assert model.latent_channels == 8
    assert model.latent_head is not None


def test_probabilistic_train_pipeline(tmp_path) -> None:
    """Verify train_pipeline succeeds with probabilistic config and records KL loss columns."""
    import yaml
    import pandas as pd

    cfg = load_config("configs/probabilistic_e3.yaml")
    cfg["training"]["epochs"] = 1
    cfg["training"]["batch_size"] = 1
    cfg["training"]["checkpoint_dir"] = str(tmp_path / "checkpoints")
    cfg["training"]["log_dir"] = str(tmp_path / "logs")
    cfg["model"]["hidden_dims"] = [8]
    cfg["model"]["latent_channels"] = 4
    cfg["data"]["img_size"] = [64, 64]

    test_cfg_path = tmp_path / "test_e3.yaml"
    with open(test_cfg_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f)

    res = train_pipeline(
        config_path=test_cfg_path,
        epochs_override=1,
        device_override="cpu",
        quiet=True,
    )

    log_csv = tmp_path / "logs" / "train_log.csv"
    assert log_csv.is_file()
    df = pd.read_csv(log_csv)

    assert "train_kl_loss" in df.columns
    assert "val_kl_loss" in df.columns
    assert "kl_weight" in df.columns
    assert df["train_loss"].iloc[0] > 0.0
    assert (tmp_path / "checkpoints" / "best_checkpoint.pt").is_file()


def test_save_probabilistic_forecast_comparison(tmp_path) -> None:
    """Verify save_probabilistic_forecast_comparison creates a valid figure file."""
    from src.utils.visualization import save_probabilistic_forecast_comparison

    t, h, w = 12, 32, 32
    input_vil = torch.rand(t, 1, h, w)
    target_vil = torch.rand(t, 1, h, w)
    ens_mean = torch.rand(t, 1, h, w)
    ens_spread = torch.rand(t, 1, h, w) * 0.1
    mask = torch.ones(t, 1, h, w)

    out_file = save_probabilistic_forecast_comparison(
        input_vil=input_vil,
        target_vil=target_vil,
        ensemble_mean=ens_mean,
        ensemble_spread=ens_spread,
        target_mask=mask,
        event_id="TEST_PROB",
        start_frame=0,
        output_dir=tmp_path,
        split="test",
        lead_times=[2, 5, 8, 11],
        model_id="E3_probabilistic",
    )

    assert Path(out_file).is_file()
    assert Path(out_file).stat().st_size > 0
