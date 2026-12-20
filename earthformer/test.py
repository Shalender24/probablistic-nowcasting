"""Target Domain Evaluation Engine for Probabilistic Earthformer.

Evaluates on the held-out Tennessee target dataset with:
  1. Monte Carlo ensemble inference (K=10 realizations).
  2. Meteorological CSI metrics at thresholds [16, 74, 133].
  3. Continuous Ranked Probability Score (CRPS) and ensemble spread.
  4. Generates visual prediction & uncertainty figures.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure workspace root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

from earthformer.dataset import build_dataloader
from earthformer.model import EarthformerProbabilistic

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_csi(pred: np.ndarray, target: np.ndarray, threshold: float, valid_mask: np.ndarray) -> float:
    """Compute Critical Success Index (CSI / Threat Score) at threshold."""
    valid = valid_mask > 0.5
    hits = np.sum((pred >= threshold) & (target >= threshold) & valid)
    misses = np.sum((pred < threshold) & (target >= threshold) & valid)
    false_alarms = np.sum((pred >= threshold) & (target < threshold) & valid)
    denom = hits + misses + false_alarms
    return float(hits / denom) if denom > 0 else 0.0


def compute_crps_ensemble(ensemble: np.ndarray, target: np.ndarray, valid_mask: np.ndarray) -> float:
    """Compute CRPS approximation across K ensemble members."""
    # ensemble: (K, H, W), target: (H, W), valid_mask: (H, W)
    K = ensemble.shape[0]
    valid = valid_mask > 0.5
    if not np.any(valid):
        return 0.0

    # Term 1: E[|X - y|]
    term1 = np.mean([np.abs(ensemble[k][valid] - target[valid]) for k in range(K)], axis=0)

    # Term 2: 0.5 * E[|X - X'|]
    diffs = []
    for i in range(K):
        for j in range(K):
            diffs.append(np.abs(ensemble[i][valid] - ensemble[j][valid]))
    term2 = 0.5 * np.mean(diffs, axis=0)

    return float(np.mean(term1 - term2))


def save_prediction_figure(
    input_seq: np.ndarray,
    target_seq: np.ndarray,
    pred_mean: np.ndarray,
    pred_var: np.ndarray,
    event_id: str,
    lead_time_idx: int,
    output_path: Path,
) -> None:
    """Save visualization showing Input, Ground Truth, Earthformer Mean, and Uncertainty."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # Input last frame
    im0 = axes[0].imshow(input_seq[-1, 0] * 254.0, cmap="viridis", vmin=0, vmax=254)
    axes[0].set_title(f"Input Frame t=0 (ID: {event_id})")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Target
    lead_min = (lead_time_idx + 1) * 5
    im1 = axes[1].imshow(target_seq[lead_time_idx, 0] * 254.0, cmap="viridis", vmin=0, vmax=254)
    axes[1].set_title(f"Ground Truth (+{lead_min} min)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Earthformer Ensemble Mean
    im2 = axes[2].imshow(pred_mean[lead_time_idx, 0] * 254.0, cmap="viridis", vmin=0, vmax=254)
    axes[2].set_title(f"Earthformer Mean (+{lead_min} min)")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    # Uncertainty (Ensemble Variance)
    im3 = axes[3].imshow(pred_var[lead_time_idx, 0] * 254.0, cmap="magma")
    axes[3].set_title(f"Predictive Uncertainty (+{lead_min} min)")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def evaluate_regime(
    regime: str,
    cfg: dict,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    num_samples: int = 10,
    save_visuals: bool = True,
) -> pd.DataFrame:
    regime_lower = regime.lower()
    lead_times = cfg["evaluation"]["lead_times"]  # [2, 5, 8, 11] -> +15, +30, +45, +60 min
    raw_thresholds = cfg["evaluation"]["thresholds"]  # [16, 74, 133]
    norm_thresholds = [t / 254.0 for t in raw_thresholds]

    logger.info("=" * 65)
    logger.info(f"EVALUATING REGIME: {regime_lower.upper()}")
    logger.info("=" * 65)

    model = None
    if regime_lower == "e0":
        logger.info("Using E0 Persistence Baseline (no model checkpoint needed).")
    else:
        regime_map = {
            "e1": ("earthformer_e1_baseline", False, False),
            "e2": ("earthformer_e2_pattern_aware", True, False),
            "e3": ("earthformer_e3_probabilistic", True, True),
        }
        regime_folder, use_pattern, use_latent = regime_map[regime_lower]
        ckpt_path = Path("outputs/checkpoints") / regime_folder / "best_model.pt"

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

        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            logger.info(f"Loaded weights from {ckpt_path}")
        else:
            logger.warning(f"Checkpoint {ckpt_path} not found! Using initialized weights.")

        model.eval()

    lead_metrics = {lt: {"csi16": [], "csi74": [], "csi133": [], "mae": [], "crps": [], "region": []} for lt in lead_times}
    fig_dir = Path("outputs/figures") / f"earthformer_{regime_lower}"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc=f"Evaluating {regime_lower.upper()}")):
            input_vil = batch["input_vil"].to(device)      # (1, 12, 1, 256, 256)
            target_vil = batch["target_vil"].to(device)    # (1, 12, 1, 256, 256)
            target_mask = batch["target_mask"].to(device)
            event_id = batch["event_id"][0]
            region = batch["region"][0] if "region" in batch else "unknown"

            if regime_lower == "e0":
                # Persistence: repeat last input frame
                last_frame = input_vil[:, -1:].repeat(1, 12, 1, 1, 1)
                ens_mean = last_frame.cpu().numpy()[0]
                ens_var = np.zeros_like(ens_mean)
                ensemble = ens_mean[np.newaxis, ...]
            elif regime_lower in ["e1", "e2"]:
                # Deterministic
                out = model(input_vil, target_gt=None, sample_noise=False)
                ens_mean = out["forecast"].cpu().numpy()[0]
                ens_var = np.zeros_like(ens_mean)
                ensemble = ens_mean[np.newaxis, ...]
            else:
                # E3: Probabilistic Monte Carlo sampling
                ensemble_preds = []
                for _ in range(num_samples):
                    out = model(input_vil, target_gt=None, sample_noise=True)
                    ensemble_preds.append(out["forecast"].cpu().numpy()[0])
                ensemble = np.array(ensemble_preds)
                ens_mean = np.mean(ensemble, axis=0)
                ens_var = np.var(ensemble, axis=0)

            target_np = target_vil.cpu().numpy()[0]
            mask_np = target_mask.cpu().numpy()[0]

            for lt in lead_times:
                p_frame = ens_mean[lt, 0]
                t_frame = target_np[lt, 0]
                m_frame = mask_np[lt, 0]

                c16 = compute_csi(p_frame, t_frame, norm_thresholds[0], m_frame)
                c74 = compute_csi(p_frame, t_frame, norm_thresholds[1], m_frame)
                c133 = compute_csi(p_frame, t_frame, norm_thresholds[2], m_frame)

                valid = m_frame > 0.5
                mae = np.mean(np.abs(p_frame[valid] - t_frame[valid])) if np.any(valid) else 0.0

                ens_frames = ensemble[:, lt, 0]
                crps = compute_crps_ensemble(ens_frames, t_frame, m_frame)

                lead_metrics[lt]["csi16"].append(c16)
                lead_metrics[lt]["csi74"].append(c74)
                lead_metrics[lt]["csi133"].append(c133)
                lead_metrics[lt]["mae"].append(mae)
                lead_metrics[lt]["crps"].append(crps)
                lead_metrics[lt]["region"].append(region)

            if save_visuals and i < 5:
                input_np = input_vil.cpu().numpy()[0]
                save_prediction_figure(
                    input_seq=input_np,
                    target_seq=target_np,
                    pred_mean=ens_mean,
                    pred_var=ens_var,
                    event_id=event_id,
                    lead_time_idx=5,  # +30m
                    output_path=fig_dir / f"{regime_lower}_{event_id}_lead30m.png",
                )

    # 1. Overall Summary
    summary_rows = []
    for lt in lead_times:
        lead_min = (lt + 1) * 5
        summary_rows.append({
            "regime": regime_lower.upper(),
            "region": "ALL_TARGET_COMBINED",
            "lead_time_min": lead_min,
            "CSI_16": np.mean(lead_metrics[lt]["csi16"]),
            "CSI_74": np.mean(lead_metrics[lt]["csi74"]),
            "CSI_133": np.mean(lead_metrics[lt]["csi133"]),
            "MAE": np.mean(lead_metrics[lt]["mae"]),
            "CRPS": np.mean(lead_metrics[lt]["crps"]),
        })

    # 2. Per-Region Breakdowns
    unique_regions = sorted(list(set(lead_metrics[lead_times[0]]["region"])))
    if len(unique_regions) > 1:
        for r_name in unique_regions:
            for lt in lead_times:
                lead_min = (lt + 1) * 5
                indices = [idx for idx, reg in enumerate(lead_metrics[lt]["region"]) if reg == r_name]
                if indices:
                    summary_rows.append({
                        "regime": regime_lower.upper(),
                        "region": r_name,
                        "lead_time_min": lead_min,
                        "CSI_16": np.mean([lead_metrics[lt]["csi16"][idx] for idx in indices]),
                        "CSI_74": np.mean([lead_metrics[lt]["csi74"][idx] for idx in indices]),
                        "CSI_133": np.mean([lead_metrics[lt]["csi133"][idx] for idx in indices]),
                        "MAE": np.mean([lead_metrics[lt]["mae"][idx] for idx in indices]),
                        "CRPS": np.mean([lead_metrics[lt]["crps"][idx] for idx in indices]),
                    })

    return pd.DataFrame(summary_rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Earthformer on Target Domain across E0, E1, E2, E3 Regimes")
    parser.add_argument("--config", type=str, default="earthformer/config.yaml")
    parser.add_argument("--regime", type=str, default="all", choices=["e0", "e1", "e2", "e3", "all"], help="Regime to evaluate (e0, e1, e2, e3, or all)")
    parser.add_argument("--h5_path", type=str, default=None)
    parser.add_argument("--manifest_test", type=str, default=None, help="Custom test manifest path (defaults to config)")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of Monte Carlo realizations for E3")
    parser.add_argument("--save_visuals", action="store_true", default=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.h5_path:
        cfg["data"]["h5_path"] = args.h5_path
    if args.manifest_test:
        cfg["data"]["manifest_test"] = args.manifest_test

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_loader = build_dataloader(
        h5_path=cfg["data"]["h5_path"],
        manifest_path=cfg["data"]["manifest_test"],
        batch_size=1,
        shuffle=False,
        num_workers=1,
        stride=cfg["data"]["eval_stride"],
    )
    logger.info(f"Loaded {len(test_loader)} target test sequences from {cfg['data']['manifest_test']}.")

    regimes_to_eval = ["e0", "e1", "e2", "e3"] if args.regime == "all" else [args.regime]
    all_results = []
    for r in regimes_to_eval:
        df = evaluate_regime(
            regime=r,
            cfg=cfg,
            test_loader=test_loader,
            device=device,
            num_samples=args.num_samples,
            save_visuals=args.save_visuals,
        )
        all_results.append(df)

    final_df = pd.concat(all_results, ignore_index=True)
    metrics_path = Path("outputs/metrics/earthformer_comparison_metrics.csv")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(metrics_path, index=False)

    print("\n" + "=" * 75)
    print("EARTHFORMER MULTI-REGION TARGET DOMAIN BENCHMARK")
    print("=" * 75)
    print(final_df.to_string(index=False))
    print(f"\nSaved comparison metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
