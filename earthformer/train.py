"""End-to-End Training Engine for Probabilistic Earthformer.

Supports:
  - Source domain training (Kansas) with strictly held-out validation.
  - Native BF16 mixed precision for H100 and FP16 for RTX GPUs.
  - Dynamic KL divergence annealing to prevent posterior collapse.
  - Checkpointing and early stopping based on validation loss.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Ensure workspace root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from earthformer.dataset import build_dataloader
from earthformer.loss import EarthformerCVAELoss
from earthformer.model import EarthformerProbabilistic

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: EarthformerCVAELoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    current_epoch: int,
    precision: str = "bf16",
    grad_clip: float = 1.0,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> dict[str, float]:
    model.train()
    total_loss, forecast_loss, pattern_loss, kl_loss = 0.0, 0.0, 0.0, 0.0
    n_batches = 0

    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_amp = precision in ["bf16", "fp16"] and device.type == "cuda"

    pbar = tqdm(loader, desc=f"Epoch {current_epoch} [Train]", leave=False)
    for batch in pbar:
        input_vil = batch["input_vil"].to(device)        # (B, 12, 1, 256, 256)
        target_vil = batch["target_vil"].to(device)      # (B, 12, 1, 256, 256)
        target_mask = batch["target_mask"].to(device)    # (B, 12, 1, 256, 256)
        target_pattern = batch["target_pattern"].to(device)

        optimizer.zero_grad()

        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pred_dict = model(input_vil, target_gt=target_vil, sample_noise=True)
                losses = criterion(pred_dict, target_vil, target_pattern, target_mask, current_epoch)
                loss = losses["total_loss"]

            if scaler is not None and precision == "fp16":
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
        else:
            pred_dict = model(input_vil, target_gt=target_vil, sample_noise=True)
            losses = criterion(pred_dict, target_vil, target_pattern, target_mask, current_epoch)
            loss = losses["total_loss"]
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += losses["total_loss"].item()
        forecast_loss += losses["forecast_loss"].item()
        pattern_loss += losses["pattern_loss"].item()
        kl_loss += losses["kl_loss"].item()
        n_batches += 1

        pbar.set_postfix({
            "tot": f"{total_loss / n_batches:.4f}",
            "fc": f"{forecast_loss / n_batches:.4f}",
            "pat": f"{pattern_loss / n_batches:.4f}",
        })

    return {
        "train_loss": total_loss / max(1, n_batches),
        "train_forecast_loss": forecast_loss / max(1, n_batches),
        "train_pattern_loss": pattern_loss / max(1, n_batches),
        "train_kl_loss": kl_loss / max(1, n_batches),
    }


def validate_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: EarthformerCVAELoss,
    device: torch.device,
    current_epoch: int,
    precision: str = "bf16",
) -> dict[str, float]:
    model.eval()
    total_loss, forecast_loss, pattern_loss, kl_loss = 0.0, 0.0, 0.0, 0.0
    n_batches = 0

    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_amp = precision in ["bf16", "fp16"] and device.type == "cuda"

    with torch.no_grad():
        for batch in loader:
            input_vil = batch["input_vil"].to(device)
            target_vil = batch["target_vil"].to(device)
            target_mask = batch["target_mask"].to(device)
            target_pattern = batch["target_pattern"].to(device)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    # During validation: sample_noise=False to evaluate deterministic expectation
                    pred_dict = model(input_vil, target_gt=None, sample_noise=False)
                    losses = criterion(pred_dict, target_vil, target_pattern, target_mask, current_epoch)
            else:
                pred_dict = model(input_vil, target_gt=None, sample_noise=False)
                losses = criterion(pred_dict, target_vil, target_pattern, target_mask, current_epoch)

            total_loss += losses["total_loss"].item()
            forecast_loss += losses["forecast_loss"].item()
            pattern_loss += losses["pattern_loss"].item()
            kl_loss += losses["kl_loss"].item()
            n_batches += 1

    return {
        "val_loss": total_loss / max(1, n_batches),
        "val_forecast_loss": forecast_loss / max(1, n_batches),
        "val_pattern_loss": pattern_loss / max(1, n_batches),
        "val_kl_loss": kl_loss / max(1, n_batches),
    }


def run_training_regime(
    regime: str,
    cfg: dict,
    device: torch.device,
) -> None:
    regime_lower = regime.lower()
    if regime_lower == "e1":
        regime_name = "earthformer_e1_baseline"
        use_pattern = False
        use_latent = False
        lambda_pattern = 0.0
        beta_kl = 0.0
    elif regime_lower == "e2":
        regime_name = "earthformer_e2_pattern_aware"
        use_pattern = True
        use_latent = False
        lambda_pattern = cfg["loss"]["lambda_pattern"]
        beta_kl = 0.0
    elif regime_lower == "e3":
        regime_name = "earthformer_e3_probabilistic"
        use_pattern = True
        use_latent = True
        lambda_pattern = cfg["loss"]["lambda_pattern"]
        beta_kl = cfg["loss"]["beta_kl_target"]
    else:
        raise ValueError(f"Unknown regime: {regime}")

    logger.info("=" * 65)
    logger.info(f"STARTING TRAINING REGIME: {regime_lower.upper()} ({regime_name})")
    logger.info(f"  Pattern branch: {use_pattern} | Latent CVAE: {use_latent} | Precision: {cfg['training']['precision']}")
    logger.info("=" * 65)

    # Setup directories
    checkpoint_dir = Path("outputs/checkpoints") / regime_name
    log_dir = Path("outputs/logs") / regime_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # DataLoaders
    train_loader = build_dataloader(
        h5_path=cfg["data"]["h5_path"],
        manifest_path=cfg["data"]["manifest_train"],
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        stride=cfg["data"]["train_stride"],
    )
    val_loader = build_dataloader(
        h5_path=cfg["data"]["h5_path"],
        manifest_path=cfg["data"]["manifest_val"],
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        stride=cfg["data"]["eval_stride"],
    )

    # Instantiate model
    model = EarthformerProbabilistic(
        in_frames=cfg["model"]["in_frames"],
        forecast_frames=cfg["model"]["forecast_frames"],
        in_channels=cfg["model"]["in_channels"],
        base_dim=cfg["model"]["base_dim"],
        latent_dim=cfg["model"]["latent_dim"],
        cuboid_size=tuple(cfg["model"]["cuboid_size"]),
        enc_depth=cfg["model"]["enc_depth"],
        dec_depth=cfg["model"]["dec_depth"],
        use_pattern_branch=use_pattern,
        use_latent_cvae=use_latent,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total trainable parameters: {total_params:,}")

    # Loss and Optimizer
    criterion = EarthformerCVAELoss(
        lambda_pattern=lambda_pattern,
        beta_kl_target=beta_kl,
        kl_warmup_epochs=cfg["loss"]["kl_warmup_epochs"],
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"], eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler() if cfg["training"]["precision"] == "fp16" else None

    best_val_loss = float("inf")
    patience_counter = 0
    history = []

    t_start = time.time()
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        t0 = time.time()
        train_res = train_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            current_epoch=epoch,
            precision=cfg["training"]["precision"],
            grad_clip=cfg["training"]["gradient_clip"],
            scaler=scaler,
        )
        val_res = validate_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            current_epoch=epoch,
            precision=cfg["training"]["precision"],
        )
        scheduler.step()

        elapsed = time.time() - t0
        logger.info(
            f"[{regime_lower.upper()}] Epoch {epoch:02d}/{cfg['training']['epochs']} ({elapsed:.1f}s) | "
            f"Train Loss: {train_res['train_loss']:.4f} (FC: {train_res['train_forecast_loss']:.4f}, KL: {train_res['train_kl_loss']:.4f}) | "
            f"Val Loss: {val_res['val_loss']:.4f}"
        )

        record = {"epoch": epoch, "time_s": elapsed, **train_res, **val_res, "lr": scheduler.get_last_lr()[0]}
        history.append(record)
        pd.DataFrame(history).to_csv(log_dir / "train_log.csv", index=False)

        # Early Stopping & Best Checkpoint
        if val_res["val_loss"] < best_val_loss:
            best_val_loss = val_res["val_loss"]
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "regime": regime_lower,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "config": cfg,
            }, checkpoint_dir / "best_model.pt")
            logger.info(f"--> Saved new best checkpoint for {regime_lower.upper()} (Val Loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg["training"]["patience"]:
                logger.info(f"Early stopping triggered after {epoch} epochs for {regime_lower.upper()}.")
                break

    total_time = (time.time() - t_start) / 60.0
    logger.info(f"[{regime_lower.upper()}] Completed in {total_time:.1f} minutes. Best Val Loss: {best_val_loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train Earthformer on Kansas Source Data across E1, E2, E3 Regimes")
    parser.add_argument("--config", type=str, default="earthformer/config.yaml", help="Path to config file")
    parser.add_argument("--regime", type=str, default="e3", choices=["e1", "e2", "e3", "all"], help="Experiment regime to train (e1, e2, e3, or all)")
    parser.add_argument("--h5_path", type=str, default=None, help="Override HDF5 dataset path (e.g. for $SLURM_TMPDIR)")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--precision", type=str, default=None, choices=["bf16", "fp16", "fp32"], help="Override precision")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Overrides
    if args.h5_path:
        cfg["data"]["h5_path"] = args.h5_path
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.precision:
        cfg["training"]["precision"] = args.precision

    set_seed(cfg["experiment"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device} | Precision: {cfg['training']['precision']}")

    if args.regime == "all":
        for r in ["e1", "e2", "e3"]:
            run_training_regime(r, cfg, device)
    else:
        run_training_regime(args.regime, cfg, device)


if __name__ == "__main__":
    main()
