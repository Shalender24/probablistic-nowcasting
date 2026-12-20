"""Training engine for radar nowcasting models (E1 Baseline and E2 Pattern-Aware).

Supports config-driven training loops with source-only validation,
early stopping, masked losses, gradient clipping, checkpointing, and CSV logging.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from src.data.dataset import create_dataloader
from src.data.split import generate_split_manifests
from src.losses import CombinedLoss, MaskedMAELoss
from src.models import build_model
from src.utils.config import load_config, save_checkpoint, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_pattern_branch: bool,
    use_probabilistic: bool = False,
    kl_weight: float = 0.0,
    max_grad_norm: float = 1.0,
    progress_bar: bool = True,
    epoch_desc: str = "Train",
) -> dict[str, float]:
    """Execute one training epoch.

    Args:
        model: Forecaster model.
        dataloader: Training DataLoader.
        criterion: Loss function.
        optimizer: PyTorch optimizer.
        device: Target device (CPU or CUDA).
        use_pattern_branch: Whether model predicts auxiliary pattern segmentation.
        use_probabilistic: Whether model uses probabilistic Gaussian latent head.
        kl_weight: Weight for KL divergence loss term.
        max_grad_norm: Maximum gradient norm for clipping (default: 1.0).
        progress_bar: Whether to display a tqdm progress bar.
        epoch_desc: Description label for progress bar.

    Returns:
        Dictionary of averaged epoch losses: 'total', 'forecast', 'pattern', 'kl'.
    """
    model.train()
    running_losses = {"total": 0.0, "forecast": 0.0, "pattern": 0.0, "kl": 0.0}
    num_batches = 0

    iterator = tqdm(dataloader, desc=epoch_desc, leave=False) if progress_bar else dataloader

    for batch in iterator:
        input_vil = batch["input_vil"].to(device)
        target_vil = batch["target_vil"].to(device)
        target_mask = batch["target_mask"].to(device)
        target_pattern = batch["target_pattern"].to(device)

        # Bug 1 fix: zero_grad must come BEFORE the forward pass, not after.
        optimizer.zero_grad()

        if use_probabilistic:
            output = model(input_vil, sample_noise=True)
        else:
            output = model(input_vil)

        if use_pattern_branch or use_probabilistic:
            pred_vil = output["pred_vil"]
            pred_pattern = output.get("pred_pattern")
            latent_mu = output.get("latent_mu")
            latent_logvar = output.get("latent_logvar")
            losses = criterion(
                pred_vil=pred_vil,
                target_vil=target_vil,
                pred_pattern=pred_pattern if use_pattern_branch else None,
                target_pattern=target_pattern if use_pattern_branch else None,
                mask=target_mask,
                latent_mu=latent_mu,
                latent_logvar=latent_logvar,
                kl_weight=kl_weight,
            )
            loss = losses["total"]
            f_loss = losses["forecast"].item()
            p_loss = losses["pattern"].item() if "pattern" in losses else 0.0
            k_loss = losses["kl"].item() if "kl" in losses else 0.0
        else:
            pred_vil = output if torch.is_tensor(output) else output["pred_vil"]
            loss = criterion(pred_vil, target_vil, target_mask)
            # Bug 4 fix: use a separate forecast loss tracker; for E1 total==forecast,
            # but keep them semantically distinct so logs stay consistent.
            f_loss = loss.item()
            p_loss = 0.0
            k_loss = 0.0

        loss.backward()

        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        optimizer.step()

        running_losses["total"] += loss.item()
        running_losses["forecast"] += f_loss
        running_losses["pattern"] += p_loss
        running_losses["kl"] += k_loss
        num_batches += 1

    denom = max(num_batches, 1)
    return {k: v / denom for k, v in running_losses.items()}


def validate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_pattern_branch: bool,
    use_probabilistic: bool = False,
    kl_weight: float = 0.0,
    progress_bar: bool = True,
    epoch_desc: str = "Val",
) -> dict[str, float]:
    """Execute validation over the source validation dataset.

    Args:
        model: Forecaster model.
        dataloader: Validation DataLoader.
        criterion: Loss function.
        device: Target device (CPU or CUDA).
        use_pattern_branch: Whether model predicts auxiliary pattern segmentation.
        use_probabilistic: Whether model uses probabilistic Gaussian latent head.
        kl_weight: Weight for KL divergence loss term.
        progress_bar: Whether to display a tqdm progress bar.
        epoch_desc: Description label for progress bar.

    Returns:
        Dictionary of averaged validation losses: 'total', 'forecast', 'pattern', 'kl'.
    """
    model.eval()
    running_losses = {"total": 0.0, "forecast": 0.0, "pattern": 0.0, "kl": 0.0}
    num_batches = 0

    iterator = tqdm(dataloader, desc=epoch_desc, leave=False) if progress_bar else dataloader

    with torch.no_grad():
        for batch in iterator:
            input_vil = batch["input_vil"].to(device)
            target_vil = batch["target_vil"].to(device)
            target_mask = batch["target_mask"].to(device)
            target_pattern = batch["target_pattern"].to(device)

            if use_probabilistic:
                # Deterministic validation rollout using predicted mean latent mu
                output = model(input_vil, sample_noise=False)
            else:
                output = model(input_vil)

            if use_pattern_branch or use_probabilistic:
                pred_vil = output["pred_vil"]
                pred_pattern = output.get("pred_pattern")
                latent_mu = output.get("latent_mu")
                latent_logvar = output.get("latent_logvar")
                losses = criterion(
                    pred_vil=pred_vil,
                    target_vil=target_vil,
                    pred_pattern=pred_pattern if use_pattern_branch else None,
                    target_pattern=target_pattern if use_pattern_branch else None,
                    mask=target_mask,
                    latent_mu=latent_mu,
                    latent_logvar=latent_logvar,
                    kl_weight=kl_weight,
                )
                loss = losses["total"]
                f_loss = losses["forecast"].item()
                p_loss = losses["pattern"].item() if "pattern" in losses else 0.0
                k_loss = losses["kl"].item() if "kl" in losses else 0.0
            else:
                pred_vil = output if torch.is_tensor(output) else output["pred_vil"]
                loss = criterion(pred_vil, target_vil, target_mask)
                f_loss = loss.item()
                p_loss = 0.0
                k_loss = 0.0

            running_losses["total"] += loss.item()
            running_losses["forecast"] += f_loss
            running_losses["pattern"] += p_loss
            running_losses["kl"] += k_loss
            num_batches += 1

    denom = max(num_batches, 1)
    return {k: v / denom for k, v in running_losses.items()}


def train_pipeline(
    config_path: str | Path,
    epochs_override: int | None = None,
    device_override: str | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run full training pipeline from configuration.

    Args:
        config_path: Path to YAML experiment configuration.
        epochs_override: Optional epoch count override (useful for fast smoke runs/tests).
        device_override: Optional device string ('cuda', 'cpu').
        quiet: If True, suppresses non-essential stdout progress bars.

    Returns:
        Dictionary containing training summary, best checkpoint path, and log dataframe.
    """
    config = load_config(config_path)

    seed = config.get("experiment", {}).get("seed", 42)
    set_seed(seed)

    if device_override:
        device = torch.device(device_override)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device} (Seed: {seed})")

    # 1. Manifests check & validation
    manifest_dir = Path(config["data"].get("split_manifest_dir", "manifests"))
    train_manifest = manifest_dir / "source_train.csv"
    val_manifest = manifest_dir / "source_val.csv"

    # Resolve h5_path early so it's available for manifest generation if needed
    h5_path = config["data"]["h5_path"]

    if not train_manifest.is_file() or not val_manifest.is_file():
        logger.info(f"Manifests missing in {manifest_dir}. Generating split manifests...")
        candidates_csv = config["data"]["candidates_csv"]
        # Bug 2 fix: h5_path is the required first positional argument.
        # Bug 3 fix: test_events is not a parameter of generate_split_manifests;
        #            the function always uses all available target-region events as test.
        source_reg = config["data"].get("source_regions", config["data"].get("source_region", "Kansas"))
        target_reg = config["data"].get("target_regions", config["data"].get("target_region", "Tennessee"))
        train_ev = config["data"].get("train_events", -1)
        val_ev = config["data"].get("val_events", 50)
        generate_split_manifests(
            h5_path=h5_path,
            candidates_csv=candidates_csv,
            output_dir=manifest_dir,
            seed=seed,
            source_region=source_reg,
            target_region=target_reg,
            train_events=train_ev,
            val_events=val_ev,
        )

    # 2. DataLoaders
    training_cfg = config.get("training", {})
    batch_size = training_cfg.get("batch_size", 2)
    num_workers = training_cfg.get("num_workers", 0)
    pin_memory = (device.type == "cuda")

    train_loader = create_dataloader(
        h5_path=h5_path,
        manifest_path=train_manifest,
        config=config,
        split="train",
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    val_loader = create_dataloader(
        h5_path=h5_path,
        manifest_path=val_manifest,
        config=config,
        split="val",
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    logger.info(f"DataLoaders initialized: {len(train_loader.dataset)} train windows, "
                f"{len(val_loader.dataset)} val windows.")

    # 3. Model construction
    model_cfg = config["model"]
    use_pattern_branch = model_cfg.get("use_pattern_branch", False)
    use_probabilistic = model_cfg.get("use_probabilistic", False) or model_cfg.get("name") in (
        "ProbabilisticForecaster",
        "ProbabilisticPatternForecaster",
    )
    model = build_model(model_cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model [{model_cfg.get('name', 'Forecaster')}] created with {total_params:,} trainable parameters.")

    # 4. Criterion construction
    loss_weights = training_cfg.get("loss_weights", {})
    kl_target_weight = loss_weights.get("kl", 0.0005) if use_probabilistic else 0.0
    warmup_epochs = training_cfg.get("warmup_epochs", 10)

    if use_pattern_branch or use_probabilistic:
        criterion = CombinedLoss(
            forecast_weight=loss_weights.get("forecast", 1.0),
            pattern_weight=loss_weights.get("pattern", 0.5) if use_pattern_branch else 0.0,
            kl_weight=kl_target_weight,
        )
    else:
        criterion = MaskedMAELoss()

    # 5. Optimizer & Scheduler
    lr = training_cfg.get("lr", 0.001)
    weight_decay = training_cfg.get("weight_decay", 0.0001)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    use_scheduler = training_cfg.get("use_scheduler", True)
    if use_scheduler:
        lr_factor = float(training_cfg.get("lr_factor", 0.5))
        lr_patience = int(training_cfg.get("lr_patience", 5))
        min_lr = float(training_cfg.get("min_lr", 1e-5))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=lr_factor, patience=lr_patience, min_lr=min_lr
        )
        logger.info(
            f"Scheduler enabled: ReduceLROnPlateau (factor={lr_factor}, patience={lr_patience}, min_lr={min_lr})"
        )
    else:
        scheduler = None
        logger.info("Scheduler disabled: Learning rate will remain constant.")

    # 6. Training parameters
    epochs = epochs_override if epochs_override is not None else training_cfg.get("epochs", 20)
    patience = training_cfg.get("patience", 5)
    checkpoint_dir = Path(training_cfg.get("checkpoint_dir", f"outputs/checkpoints/{config['experiment']['id']}"))
    log_dir = Path(training_cfg.get("log_dir", f"outputs/logs/{config['experiment']['id']}"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    patience_counter = 0
    train_log: list[dict[str, Any]] = []
    best_checkpoint_path = checkpoint_dir / "best_checkpoint.pt"

    logger.info(f"Starting training for {epochs} epochs (Early stopping patience={patience})...")

    for epoch in range(1, epochs + 1):
        # Calculate active KL weight according to beta-annealing schedule
        if use_probabilistic and warmup_epochs > 0:
            current_kl_weight = kl_target_weight * min(1.0, epoch / warmup_epochs)
        else:
            current_kl_weight = kl_target_weight

        train_losses = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            use_pattern_branch=use_pattern_branch,
            use_probabilistic=use_probabilistic,
            kl_weight=current_kl_weight,
            max_grad_norm=1.0,
            progress_bar=not quiet,
            epoch_desc=f"Epoch {epoch}/{epochs} [Train]",
        )

        val_losses = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            use_pattern_branch=use_pattern_branch,
            use_probabilistic=use_probabilistic,
            kl_weight=current_kl_weight,
            progress_bar=not quiet,
            epoch_desc=f"Epoch {epoch}/{epochs} [Val]",
        )

        # Issue 7 fix: step the scheduler on the forecast validation loss, not the
        # total loss. For E2 the total loss includes the pattern (BCE+Dice) component
        # which is inherently larger and noisier, causing premature LR decay.
        if scheduler is not None:
            scheduler.step(val_losses["forecast"])

        # Issue 10 fix: capture current_lr AFTER scheduler.step so the logged value
        # reflects the LR that will be used on the NEXT epoch, matching the convention
        # "LR at end of epoch N = LR applied at epoch N+1".
        current_lr = optimizer.param_groups[0]["lr"]

        log_entry = {
            "epoch": epoch,
            "train_loss": train_losses["total"],
            "train_forecast_loss": train_losses["forecast"],
            "train_pattern_loss": train_losses["pattern"],
            "val_loss": val_losses["total"],
            "val_forecast_loss": val_losses["forecast"],
            "val_pattern_loss": val_losses["pattern"],
            "lr": current_lr,
        }
        if use_probabilistic:
            log_entry["train_kl_loss"] = train_losses["kl"]
            log_entry["val_kl_loss"] = val_losses["kl"]
            log_entry["kl_weight"] = current_kl_weight
        train_log.append(log_entry)

        kl_str = f", KL: {train_losses['kl']:.5f} (w={current_kl_weight:.5f})" if use_probabilistic else ""
        logger.info(
            f"Epoch {epoch:2d}/{epochs:2d} | "
            f"Train Loss: {train_losses['total']:.5f} (Fc: {train_losses['forecast']:.5f}, Pat: {train_losses['pattern']:.5f}{kl_str}) | "
            f"Val Loss: {val_losses['total']:.5f} (Fc: {val_losses['forecast']:.5f}, Pat: {val_losses['pattern']:.5f}) | "
            f"LR: {current_lr:.6f}"
        )

        # Checkpoint if validation improved
        if val_losses["total"] < best_val_loss:
            best_val_loss = val_losses["total"]
            patience_counter = 0
            save_checkpoint(
                path=best_checkpoint_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_val_loss=best_val_loss,
                config=config,
            )
            logger.info(f"  --> Saved new best checkpoint to {best_checkpoint_path} (val_loss={best_val_loss:.5f})")
        else:
            patience_counter += 1
            logger.info(f"  --> No validation improvement ({patience_counter}/{patience})")

        if patience_counter >= patience:
            logger.info(f"Early stopping triggered at epoch {epoch} (Patience={patience}).")
            break

    # Save training log to CSV
    log_df = pd.DataFrame(train_log)
    log_csv_path = log_dir / "train_log.csv"
    log_df.to_csv(log_csv_path, index=False)
    logger.info(f"Training log saved to {log_csv_path}")

    return {
        "best_val_loss": best_val_loss,
        "best_checkpoint_path": best_checkpoint_path,
        "log_path": log_csv_path,
        "history": log_df,
    }


def main(config_path: str, epochs: int | None = None, device: str | None = None) -> None:
    """CLI entrypoint for model training."""
    train_pipeline(config_path=config_path, epochs_override=epochs, device_override=device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ConvLSTM radar nowcasting model (E1 or E2)")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML configuration")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override")
    parser.add_argument("--device", type=str, default=None, help="Device override ('cuda' or 'cpu')")
    args = parser.parse_args()

    main(config_path=args.config, epochs=args.epochs, device=args.device)
