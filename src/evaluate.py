"""Evaluation engine and comparative reporting for radar nowcasting models.

Evaluates E0 (Persistence), E1 (ConvLSTM Baseline), and E2 (Pattern-Aware ConvLSTM)
on source validation (Kansas) and target test (Tennessee) datasets. Computes pixel-level
and object-level meteorological metrics across lead times and thresholds, generates
side-by-side visualizations, and produces cross-region generalization comparison reports.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import SEVIRDataset
from src.metrics.object_metrics import compute_object_metrics_sequence
from src.metrics.pixel_metrics import compute_metrics_by_lead_time
from src.models import PersistenceModel
from src.utils.config import load_checkpoint, load_config, set_seed
from src.utils.visualization import (
    plot_cross_region_comparison,
    plot_generalization_gap,
    plot_lead_time_comparison,
    plot_training_curves,
    save_forecast_comparison,
    save_probabilistic_forecast_comparison,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_model(
    config_path: str | Path,
    split: str,
    checkpoint_path: str | Path | None = None,
    num_visualizations: int = 5,
    metrics_dir: str | Path = "outputs/metrics",
    figures_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate a trained model and Persistence benchmark on a specified split.

    Args:
        config_path: Path to experiment YAML config.
        split: One of 'source_val' or 'target_test'.
        checkpoint_path: Path to .pt checkpoint. If None, loaded from config default.
        num_visualizations: Number of event samples to generate visual forecast panels for.
        metrics_dir: Directory to save per-sample and aggregated metrics CSVs.
        figures_dir: Directory to save visual figures. If None, taken from config.

    Returns:
        (results_df, agg_df): Per-sample metrics and aggregated metrics DataFrames.
    """
    config = load_config(config_path)
    seed = config.get("experiment", {}).get("seed", 42)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using evaluation device: %s", device)

    # 1. Resolve split manifest and dataset parameters
    manifest_dir = Path(config.get("data", {}).get("split_manifest_dir", "manifests"))
    if split == "source_val":
        manifest_path = manifest_dir / "source_val.csv"
    elif split == "target_test":
        manifest_path = manifest_dir / "target_test.csv"
    elif (manifest_dir / f"{split}.csv").is_file():
        manifest_path = manifest_dir / f"{split}.csv"
    elif Path(split).is_file():
        manifest_path = Path(split)
    else:
        raise ValueError(f"Unknown split: '{split}'. Could not find matching manifest in {manifest_dir}.")

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    h5_path = config["data"]["h5_path"]
    input_frames = config["data"].get("input_frames", 12)
    forecast_frames = config["data"].get("forecast_frames", 12)
    stride = config["data"].get("eval_stride", 12)
    img_size = tuple(config["data"].get("img_size", (256, 256)))
    pattern_threshold = config["data"].get("pattern_threshold", 74)
    sentinel = config["data"].get("missing_sentinel", 255)
    normalize_scale = config["data"].get("normalize_scale", 254.0)

    dataset = SEVIRDataset(
        h5_path=h5_path,
        manifest_path=manifest_path,
        input_frames=input_frames,
        forecast_frames=forecast_frames,
        img_size=img_size,
        stride=stride,
        pattern_threshold=pattern_threshold,
        sentinel=sentinel,
        normalize_scale=normalize_scale,
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    logger.info("Loaded %s split with %d samples (stride=%d).", split, len(dataset), stride)

    # 2. Load model checkpoint
    if checkpoint_path is None:
        ckpt_dir = config.get("training", {}).get("checkpoint_dir", "outputs/checkpoints")
        checkpoint_path = Path(ckpt_dir) / "best_checkpoint.pt"

    model, _ = load_checkpoint(checkpoint_path, device=device)
    model.eval()
    model_id = config.get("experiment", {}).get("id", "model")
    logger.info("Loaded model '%s' from checkpoint: %s", model_id, checkpoint_path)

    # 3. Setup persistence baseline
    persistence = PersistenceModel(forecast_frames=forecast_frames)

    # 4. Evaluation settings
    lead_times = config.get("evaluation", {}).get("lead_times", [2, 5, 8, 11])
    # Ensure lead times are within 0 to forecast_frames-1
    lead_times = [lt if lt < forecast_frames else lt - 1 for lt in lead_times]
    lead_times = sorted(list(set(lead_times)))

    thresholds = config.get("data", {}).get("eval_thresholds", [16, 74, 133, 160])

    if figures_dir is None:
        figures_dir = config.get("evaluation", {}).get(
            "figures_dir", f"outputs/figures/{model_id}"
        )
    figures_path = Path(figures_dir)
    save_figs = config.get("evaluation", {}).get("save_figures", True)

    all_pixel_results: list[pd.DataFrame] = []
    all_obj_results: list[pd.DataFrame] = []

    # 5. Inference loop
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Evaluating [{split}]")):
            input_vil = batch["input_vil"].to(device)  # (1, 12, 1, H, W)
            target_vil = batch["target_vil"]  # (1, 12, 1, H, W)
            target_mask = batch["target_mask"]  # (1, 12, 1, H, W)
            target_pattern = batch["target_pattern"]  # (1, 12, 1, H, W)
            event_id = str(batch["event_id"][0])
            start_frame = int(batch["start_frame"].item())

            # Model prediction
            is_probabilistic = getattr(model, "use_probabilistic", False)
            if is_probabilistic:
                output = model(input_vil, sample_noise=False)
            else:
                output = model(input_vil)
            pred_vil = output["pred_vil"].cpu()  # (1, 12, 1, H, W)
            pred_pattern = output.get("pred_pattern", None)
            if pred_pattern is not None:
                pred_pattern = pred_pattern.cpu()

            # Persistence prediction
            persistence_output = persistence(input_vil.cpu())
            pers_vil = persistence_output["pred_vil"]  # (1, 12, 1, H, W)

            # Convert to numpy (12, H, W)
            pred_np = pred_vil[0, :, 0].numpy()
            target_np = target_vil[0, :, 0].numpy()
            mask_np = target_mask[0, :, 0].numpy()
            pers_np = pers_vil[0, :, 0].numpy()
            target_pattern_np = target_pattern[0, :, 0].numpy()

            if pred_pattern is not None:
                # Raw logits converted to binary mask via sigmoid > 0.5
                pred_pat_prob = torch.sigmoid(pred_pattern[0, :, 0]).numpy()
                pred_pat_bin = (pred_pat_prob > 0.5).astype(np.uint8)
            else:
                pred_pat_bin = None

            # Pixel metrics for Model
            model_pixel_df = compute_metrics_by_lead_time(
                pred_np, target_np, mask_np, lead_times, thresholds, scale=normalize_scale
            )
            model_pixel_df["model"] = model_id
            model_pixel_df["event_id"] = event_id
            model_pixel_df["start_frame"] = start_frame
            model_pixel_df["split"] = split

            # Pixel metrics for Persistence (E0)
            pers_pixel_df = compute_metrics_by_lead_time(
                pers_np, target_np, mask_np, lead_times, thresholds, scale=normalize_scale
            )
            pers_pixel_df["model"] = "E0_persistence"
            pers_pixel_df["event_id"] = event_id
            pers_pixel_df["start_frame"] = start_frame
            pers_pixel_df["split"] = split

            all_pixel_results.append(model_pixel_df)
            all_pixel_results.append(pers_pixel_df)

            # Object metrics (if pattern predictions exist)
            if pred_pat_bin is not None:
                obj_df = compute_object_metrics_sequence(
                    pred_pat_bin, target_pattern_np, lead_times
                )
                obj_df["model"] = model_id
                obj_df["event_id"] = event_id
                obj_df["start_frame"] = start_frame
                obj_df["split"] = split
                all_obj_results.append(obj_df)

            # Save visualizations for first N samples
            if save_figs and batch_idx < num_visualizations:
                save_forecast_comparison(
                    input_vil=input_vil[0].cpu(),
                    target_vil=target_vil[0],
                    pred_vil=pred_vil[0],
                    persistence_vil=pers_vil[0],
                    target_mask=target_mask[0],
                    target_pattern=target_pattern[0],
                    pred_pattern=pred_pattern[0] if pred_pattern is not None else None,
                    event_id=event_id,
                    start_frame=start_frame,
                    output_dir=figures_path,
                    split=split,
                    lead_times=lead_times,
                    model_id=model_id,
                )
                if is_probabilistic:
                    num_samples = config.get("evaluation", {}).get("num_ensemble_samples", 10)
                    ensemble = model.sample_ensemble(input_vil, num_samples=num_samples)
                    ens_mean = ensemble.mean(dim=1)[0].cpu()
                    ens_spread = ensemble.std(dim=1)[0].cpu()
                    save_probabilistic_forecast_comparison(
                        input_vil=input_vil[0].cpu(),
                        target_vil=target_vil[0],
                        ensemble_mean=ens_mean,
                        ensemble_spread=ens_spread,
                        target_mask=target_mask[0],
                        event_id=event_id,
                        start_frame=start_frame,
                        output_dir=figures_path,
                        split=split,
                        lead_times=lead_times,
                        model_id=model_id,
                    )

    # 6. Aggregate results
    results_df = pd.concat(all_pixel_results, ignore_index=True)

    agg_df = (
        results_df.groupby(["model", "lead_time_frame", "lead_time_min", "threshold"])
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            csi_mean=("csi", "mean"),
            csi_std=("csi", "std"),
            pod_mean=("pod", "mean"),
            far_mean=("far", "mean"),
        )
        .reset_index()
    )
    agg_df["split"] = split

    # 7. Save to metrics directory
    m_dir = Path(metrics_dir)
    m_dir.mkdir(parents=True, exist_ok=True)

    model_per_sample_path = m_dir / f"{split}_{model_id}_per_sample.csv"
    model_agg_path = m_dir / f"{split}_{model_id}_aggregated.csv"
    results_df.to_csv(model_per_sample_path, index=False)
    agg_df.to_csv(model_agg_path, index=False)

    # Update unified split files
    split_per_sample_path = m_dir / f"{split}_per_sample.csv"
    split_agg_path = m_dir / f"{split}_aggregated.csv"

    if split_per_sample_path.is_file():
        existing_res = pd.read_csv(split_per_sample_path)
        # Drop previous results for this model to avoid duplication
        existing_res = existing_res[existing_res["model"] != model_id]
        combined_res = pd.concat([existing_res, results_df], ignore_index=True).drop_duplicates(
            subset=["model", "event_id", "start_frame", "lead_time_frame", "threshold"]
        )
    else:
        combined_res = results_df

    combined_res.to_csv(split_per_sample_path, index=False)

    # Re-aggregate unified file
    unified_agg = (
        combined_res.groupby(["model", "lead_time_frame", "lead_time_min", "threshold"])
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            csi_mean=("csi", "mean"),
            csi_std=("csi", "std"),
            pod_mean=("pod", "mean"),
            far_mean=("far", "mean"),
        )
        .reset_index()
    )
    unified_agg["split"] = split
    unified_agg.to_csv(split_agg_path, index=False)

    if all_obj_results:
        obj_df_all = pd.concat(all_obj_results, ignore_index=True)
        obj_path = m_dir / f"{split}_{model_id}_object_metrics.csv"
        obj_df_all.to_csv(obj_path, index=False)
        logger.info("Saved object metrics to %s", obj_path)

    logger.info("Successfully evaluated %s on %s.", model_id, split)
    print(f"\n{'='*70}\nEVALUATION RESULTS: {model_id} on {split}\n{'='*70}")
    print(agg_df.to_string(index=False))

    return results_df, agg_df


def generate_comparison_report(
    metrics_dir: str | Path = "outputs/metrics",
    output_dir: str | Path = "outputs/figures/comparison",
    log_dir_e1: str | Path = "outputs/logs/E1_baseline",
    log_dir_e2: str | Path = "outputs/logs/E2_pattern_aware",
    log_dir_e3: str | Path = "outputs/logs/E3_probabilistic",
) -> pd.DataFrame:
    """Generate final cross-model, cross-region comparison tables and figures.

    Answers:
      RQ1: Conventional model transferability & generalization gap.
      RQ2: Value of pattern supervision.
      RQ3: Boundary regarding domain adaptation.

    Outputs:
      1. Unified metric comparison table (final_comparison.csv)
      2. Generalization gap table (generalization_gap.csv)
      3. Publication figures (lead-time curves, cross-region bar charts, gap plots)
    """
    m_dir = Path(metrics_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_agg_path = m_dir / "source_val_aggregated.csv"
    target_agg_path = m_dir / "target_test_aggregated.csv"

    if not source_agg_path.is_file() or not target_agg_path.is_file():
        raise FileNotFoundError(
            f"Both source ({source_agg_path}) and target ({target_agg_path}) "
            "aggregated CSV files must exist before running --compare."
        )

    s_df = pd.read_csv(source_agg_path)
    t_df = pd.read_csv(target_agg_path)

    s_df["split"] = "source_val"
    t_df["split"] = "target_test"

    # Merge on keys
    join_keys = ["model", "lead_time_frame", "lead_time_min", "threshold"]
    merged = pd.merge(
        s_df,
        t_df,
        on=join_keys,
        suffixes=("_source", "_target"),
    )

    # Compute Generalization Gap: source - target for CSI; target - source for errors
    merged["delta_csi"] = merged["csi_mean_source"] - merged["csi_mean_target"]
    merged["delta_mae"] = merged["mae_mean_target"] - merged["mae_mean_source"]
    merged["delta_rmse"] = merged["rmse_mean_target"] - merged["rmse_mean_source"]

    gap_path = m_dir / "generalization_gap.csv"
    merged.to_csv(gap_path, index=False)

    # Combined all results
    combined_all = pd.concat([s_df, t_df], ignore_index=True)
    comp_path = m_dir / "final_comparison.csv"
    combined_all.to_csv(comp_path, index=False)

    # Generate Figures
    logger.info("Generating publication comparison figures in %s ...", out_dir)

    # 1. Training Curves (if log files exist)
    log_e1 = Path(log_dir_e1) / "train_log.csv"
    if log_e1.is_file():
        plot_training_curves(log_e1, out_dir / "training_curves_E1.png", "E1 Baseline")
    log_e2 = Path(log_dir_e2) / "train_log.csv"
    if log_e2.is_file():
        plot_training_curves(log_e2, out_dir / "training_curves_E2.png", "E2 Pattern-Aware")
    log_e3 = Path(log_dir_e3) / "train_log.csv"
    if log_e3.is_file():
        plot_training_curves(log_e3, out_dir / "training_curves_E3.png", "E3 Probabilistic")

    # 2. Lead Time Curves
    plot_lead_time_comparison(
        target_agg_path,
        out_dir / "csi_vs_leadtime_target_threshold74.png",
        metric="csi",
        threshold=74,
    )
    plot_lead_time_comparison(
        source_agg_path,
        out_dir / "csi_vs_leadtime_source_threshold74.png",
        metric="csi",
        threshold=74,
    )
    plot_lead_time_comparison(
        target_agg_path,
        out_dir / "mae_vs_leadtime_target.png",
        metric="mae",
    )

    # 3. Cross-Region Comparison Bar Chart
    plot_cross_region_comparison(
        source_agg_path,
        target_agg_path,
        out_dir / "cross_region_comparison.png",
        metric="csi",
        threshold=74,
        lead_time_min=30,
    )

    # 4. Generalization Gap Plot
    sub_gap = merged[np.isclose(merged["threshold"], 74)]
    if not sub_gap.empty:
        plot_generalization_gap(
            sub_gap,
            out_dir / "generalization_gap.png",
            metric="csi",
            threshold=74,
        )

    # Scientific Summary Output
    print(f"\n{'='*75}\nFINAL SCIENTIFIC COMPARISON & RESEARCH QUESTION SUMMARY\n{'='*75}")

    # Inspect E1 transferability (RQ1)
    e1_gap = merged[(merged["model"] == "E1_convlstm_baseline") & (np.isclose(merged["threshold"], 74))]
    if not e1_gap.empty:
        print("\n--- RQ1: How well does a conventional forecasting model transfer? ---")
        for _, row in e1_gap.iterrows():
            print(
                f"  Lead Time +{int(row['lead_time_min']):02d} min: "
                f"Source CSI={row['csi_mean_source']:.4f}, "
                f"Target CSI={row['csi_mean_target']:.4f} "
                f"--> Generalization Gap Delta_CSI = {row['delta_csi']:+.4f}"
            )

    # Inspect E2 pattern supervision benefit (RQ2)
    e2_gap = merged[(merged["model"] == "E2_pattern_aware") & (np.isclose(merged["threshold"], 74))]
    if not e2_gap.empty and not e1_gap.empty:
        print("\n--- RQ2: Does auxiliary pattern supervision improve forecast quality? ---")
        comp = pd.merge(
            e1_gap[["lead_time_min", "csi_mean_target", "mae_mean_target"]],
            e2_gap[["lead_time_min", "csi_mean_target", "mae_mean_target"]],
            on="lead_time_min",
            suffixes=("_E1", "_E2"),
        )
        for _, row in comp.iterrows():
            csi_diff = row["csi_mean_target_E2"] - row["csi_mean_target_E1"]
            mae_diff = row["mae_mean_target_E1"] - row["mae_mean_target_E2"]
            print(
                f"  Lead Time +{int(row['lead_time_min']):02d} min (Target): "
                f"E1 CSI={row['csi_mean_target_E1']:.4f} vs E2 CSI={row['csi_mean_target_E2']:.4f} "
                f"(Delta = {csi_diff:+.4f}) | "
                f"MAE: E1={row['mae_mean_target_E1']:.4f} vs E2={row['mae_mean_target_E2']:.4f} "
                f"(Improvement = {mae_diff:+.4f})"
            )

    # Inspect E3 probabilistic model comparison (RQ3)
    e3_gap = merged[(merged["model"] == "E3_probabilistic") & (np.isclose(merged["threshold"], 74))]
    if not e3_gap.empty and not e1_gap.empty:
        print("\n--- RQ3: How does the probabilistic pattern forecaster (E3) compare to E1 and E2? ---")
        comp_parts = [
            e1_gap[["lead_time_min", "csi_mean_target", "mae_mean_target"]].rename(
                columns={"csi_mean_target": "csi_E1", "mae_mean_target": "mae_E1"}
            ),
            e3_gap[["lead_time_min", "csi_mean_target", "mae_mean_target"]].rename(
                columns={"csi_mean_target": "csi_E3", "mae_mean_target": "mae_E3"}
            ),
        ]
        if not e2_gap.empty:
            comp_parts.insert(1, e2_gap[["lead_time_min", "csi_mean_target", "mae_mean_target"]].rename(
                columns={"csi_mean_target": "csi_E2", "mae_mean_target": "mae_E2"}
            ))

        comp3 = comp_parts[0]
        for p in comp_parts[1:]:
            comp3 = pd.merge(comp3, p, on="lead_time_min")

        for _, row in comp3.iterrows():
            csi_diff_e3_e1 = row["csi_E3"] - row["csi_E1"]
            mae_diff_e3_e1 = row["mae_E1"] - row["mae_E3"]
            e2_csi_str = f"vs E2={row['csi_E2']:.4f} " if "csi_E2" in row else ""
            print(
                f"  Lead Time +{int(row['lead_time_min']):02d} min (Target): "
                f"E1={row['csi_E1']:.4f} {e2_csi_str}vs E3={row['csi_E3']:.4f} "
                f"(E3-E1 CSI Delta = {csi_diff_e3_e1:+.4f}) | "
                f"MAE: E1={row['mae_E1']:.4f} vs E3={row['mae_E3']:.4f} (E3 Improvement = {mae_diff_e3_e1:+.4f})"
            )
    else:
        print("\n--- RQ3: Probabilistic model (E3) evaluation ---")
        print("  Note: E3 metrics not found in merged splits. Ensure E3 is evaluated on both source_val and target_test.")
    print(f"{'='*75}\n")

    return merged


def main() -> None:
    """CLI entry point for model evaluation and cross-model comparison."""
    parser = argparse.ArgumentParser(description="Evaluate nowcasting models and generate comparison reports.")
    parser.add_argument("--config", type=str, default=None, help="Path to experiment config YAML.")
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Dataset split to evaluate (e.g. source_val, target_test, or regional target_test_tennessee).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional path to model checkpoint (.pt).",
    )
    parser.add_argument(
        "--visualizations",
        type=int,
        default=5,
        help="Number of forecast comparison samples to plot.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Generate final cross-model, cross-region comparison tables and figures.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/figures/comparison",
        help="Output directory for comparison figures.",
    )
    parser.add_argument(
        "--metrics_dir",
        type=str,
        default="outputs/metrics",
        help="Directory where metrics CSV files are stored.",
    )
    args = parser.parse_args()

    if args.compare:
        generate_comparison_report(
            metrics_dir=args.metrics_dir,
            output_dir=args.output,
        )
    else:
        if args.config is None or args.split is None:
            parser.error("--config and --split are required when not running with --compare.")
        evaluate_model(
            config_path=args.config,
            split=args.split,
            checkpoint_path=args.checkpoint,
            num_visualizations=args.visualizations,
            metrics_dir=args.metrics_dir,
        )


if __name__ == "__main__":
    main()
