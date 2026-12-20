"""Configuration loading, reproducibility seed setting, and checkpoint helpers."""

from __future__ import annotations

import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.models import build_model


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load an experiment YAML configuration file.

    If the config contains a 'data_config' key pointing to another YAML file,
    load that file and nest its contents under the 'data' key.

    Args:
        config_path: Path to the experiment configuration YAML.

    Returns:
        Merged configuration dictionary.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if "data_config" in config and config["data_config"]:
        data_cfg_path = Path(config["data_config"])
        # Resolve relative to cwd or config file directory
        if not data_cfg_path.is_file():
            alt_path = path.parent / data_cfg_path
            if alt_path.is_file():
                data_cfg_path = alt_path
            else:
                raise FileNotFoundError(
                    f"Referenced data_config file not found: {data_cfg_path} (also checked {alt_path})"
                )

        with open(data_cfg_path, "r", encoding="utf-8") as df:
            data_dict = yaml.safe_load(df) or {}

        # If data.yaml has a top-level 'data' section, unwrap it or keep as-is
        config["data"] = data_dict.get("data", data_dict)

    return config


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility across Python, NumPy, and PyTorch.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_checkpoint(
    path: str | Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    best_val_loss: float,
    config: dict[str, Any],
) -> None:
    """Save training checkpoint to disk.

    Args:
        path: Path where checkpoint will be saved.
        epoch: Current epoch index.
        model: PyTorch model instance.
        optimizer: PyTorch optimizer instance.
        scheduler: LR scheduler instance (or None).
        best_val_loss: Best validation loss recorded so far.
        config: Full configuration dictionary used during training.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_val_loss": float(best_val_loss),
        "config": config,
    }
    torch.save(checkpoint, dest)


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a trained model and its configuration from a checkpoint.

    Args:
        checkpoint_path: Path to checkpoint .pt file.
        device: Target device to load model weights onto.

    Returns:
        (model, config) tuple where model is in eval mode on specified device.
    """
    dest = Path(checkpoint_path)
    if not dest.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {dest}")

    checkpoint = torch.load(dest, map_location=device, weights_only=False)
    config = checkpoint["config"]

    model = build_model(config["model"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, config
