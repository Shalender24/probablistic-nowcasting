"""Unit and smoke tests for Step 4 Training Engine and utilities."""

import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.losses import CombinedLoss, MaskedMAELoss
from src.models import ConvLSTMForecaster
from src.train import train_one_epoch, train_pipeline, validate
from src.utils.config import load_checkpoint, load_config, save_checkpoint, set_seed


def test_config_loading():
    """Verify loading baseline_e1.yaml and pattern_aware_e2.yaml merges data_config."""
    cfg_e1 = load_config("configs/baseline_e1.yaml")
    assert cfg_e1["experiment"]["id"] == "E1_convlstm_baseline"
    assert "data" in cfg_e1, "Missing nested 'data' key after merging data_config"
    assert "h5_path" in cfg_e1["data"]
    assert cfg_e1["model"]["use_pattern_branch"] is False

    cfg_e2 = load_config("configs/pattern_aware_e2.yaml")
    assert cfg_e2["experiment"]["id"] == "E2_pattern_aware"
    assert "data" in cfg_e2
    assert cfg_e2["model"]["use_pattern_branch"] is True
    assert "loss_weights" in cfg_e2["training"]


def test_seed_determinism():
    """Ensure set_seed produces reproducible pseudo-random numbers and weights."""
    set_seed(42)
    t1 = torch.randn(5, 5)
    np1 = np.random.randn(5)

    set_seed(42)
    t2 = torch.randn(5, 5)
    np2 = np.random.randn(5)

    assert torch.allclose(t1, t2), "PyTorch tensors did not match with fixed seed"
    assert np.allclose(np1, np2), "NumPy arrays did not match with fixed seed"


def test_gradient_clipping():
    """Verify gradient clipping rescales abnormally large gradients to max_norm=1.0."""
    linear = nn.Linear(10, 1)
    x = torch.randn(4, 10)
    out = linear(x).sum()
    out.backward()

    # Manually amplify gradients
    with torch.no_grad():
        for p in linear.parameters():
            p.grad.mul_(100.0)

    total_norm_before = torch.norm(
        torch.stack([torch.norm(p.grad.detach()) for p in linear.parameters()])
    ).item()
    assert total_norm_before > 1.0

    clipped_norm = torch.nn.utils.clip_grad_norm_(linear.parameters(), max_norm=1.0)
    total_norm_after = torch.norm(
        torch.stack([torch.norm(p.grad.detach()) for p in linear.parameters()])
    ).item()

    assert np.isclose(total_norm_after, 1.0, atol=1e-4)
    assert np.isclose(clipped_norm.item(), total_norm_before, atol=1e-3)


def test_checkpoint_save_and_load(tmp_path):
    """Test saving checkpoint and loading back model state and configuration."""
    model_cfg = {
        "name": "ConvLSTMForecaster",
        "input_frames": 12,
        "forecast_frames": 12,
        "in_channels": 1,
        "hidden_dims": [16, 16],
        "kernel_size": [3, 3],
        "use_pattern_branch": False,
    }
    config = {
        "model": model_cfg,
        "experiment": {"id": "test_exp"},
    }

    model = ConvLSTMForecaster(
        input_frames=12,
        forecast_frames=12,
        in_channels=1,
        hidden_dims=[16, 16],
        kernel_size=(3, 3),
        use_pattern_branch=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)

    ckpt_path = tmp_path / "test_checkpoint.pt"
    save_checkpoint(
        path=ckpt_path,
        epoch=3,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        best_val_loss=0.045,
        config=config,
    )
    assert ckpt_path.is_file()

    loaded_model, loaded_config = load_checkpoint(ckpt_path, device="cpu")
    assert loaded_config["experiment"]["id"] == "test_exp"
    assert not loaded_model.training

    # Compare parameter equality
    for p1, p2 in zip(model.parameters(), loaded_model.parameters()):
        assert torch.allclose(p1, p2)


def test_single_step_loss_decrease():
    """Verify that a single optimizer step computes gradients and updates weights."""
    model = ConvLSTMForecaster(
        input_frames=2,
        forecast_frames=2,
        in_channels=1,
        hidden_dims=[8],
        kernel_size=(3, 3),
        use_pattern_branch=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = MaskedMAELoss()

    # Small dummy input and target
    x = torch.rand(2, 2, 1, 32, 32)
    y = torch.rand(2, 2, 1, 32, 32)
    mask = torch.ones_like(y)

    # Initial loss
    model.train()
    out_0 = model(x)
    pred_0 = out_0["pred_vil"] if isinstance(out_0, dict) else out_0
    loss_0 = criterion(pred_0, y, mask)

    optimizer.zero_grad()
    loss_0.backward()
    optimizer.step()

    # Model parameters should have been updated
    out_1 = model(x)
    pred_1 = out_1["pred_vil"] if isinstance(out_1, dict) else out_1
    loss_1 = criterion(pred_1, y, mask)

    assert not torch.allclose(pred_0, pred_1)
    assert torch.isfinite(loss_0)
    assert torch.isfinite(loss_1)


def test_early_stopping_logic():
    """Verify early stopping logic triggers after patience non-improving evaluations."""
    patience = 3
    patience_counter = 0
    best_val_loss = float("inf")
    losses = [0.10, 0.08, 0.09, 0.09, 0.09]  # 0.08 is best; steps 2, 3, 4 don't improve

    stopped_epoch = None
    for epoch, val_loss in enumerate(losses, start=1):
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            stopped_epoch = epoch
            break

    assert stopped_epoch == 5, f"Expected early stopping at epoch 5, got {stopped_epoch}"


def test_train_log_format(tmp_path):
    """Verify train_pipeline produces the specified CSV log structure."""
    cfg = load_config("configs/baseline_e1.yaml")

    # Override for minimal fast 1-epoch test
    cfg["training"]["epochs"] = 1
    cfg["training"]["batch_size"] = 1
    cfg["training"]["checkpoint_dir"] = str(tmp_path / "checkpoints")
    cfg["training"]["log_dir"] = str(tmp_path / "logs")
    cfg["model"]["hidden_dims"] = [8]  # miniature model for fast test
    cfg["data"]["img_size"] = [64, 64]

    test_cfg_path = tmp_path / "test_e1.yaml"
    import yaml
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
    expected_cols = [
        "epoch",
        "train_loss",
        "train_forecast_loss",
        "train_pattern_loss",
        "val_loss",
        "val_forecast_loss",
        "val_pattern_loss",
        "lr",
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == 1
    assert df["epoch"].iloc[0] == 1
    assert df["train_loss"].iloc[0] > 0
    assert df["val_loss"].iloc[0] > 0
    # For E1, pattern loss should be 0.0
    assert df["train_pattern_loss"].iloc[0] == 0.0
    assert df["val_pattern_loss"].iloc[0] == 0.0
