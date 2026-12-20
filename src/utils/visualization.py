"""Visualization utilities for forecast comparisons, training curves, and metric evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def _to_numpy_2d(tensor_or_arr: torch.Tensor | np.ndarray) -> np.ndarray:
    """Ensure array is a 2D float numpy array."""
    if isinstance(tensor_or_arr, torch.Tensor):
        arr = tensor_or_arr.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor_or_arr)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    return arr.astype(np.float32)


def save_forecast_comparison(
    input_vil: torch.Tensor | np.ndarray,
    target_vil: torch.Tensor | np.ndarray,
    pred_vil: torch.Tensor | np.ndarray,
    persistence_vil: torch.Tensor | np.ndarray,
    target_mask: torch.Tensor | np.ndarray,
    target_pattern: torch.Tensor | np.ndarray | None = None,
    pred_pattern: torch.Tensor | np.ndarray | None = None,
    event_id: str = "unknown",
    start_frame: int = 0,
    output_dir: str | Path = "outputs/figures",
    split: str = "eval",
    lead_times: Sequence[int] = (2, 5, 8, 11),
    model_id: str = "Model",
    dpi: int = 150,
) -> Path:
    """Save a multi-panel forecast comparison figure across multiple lead times.

    Layout:
      Each row corresponds to a lead time (+15, +30, +45, +60 min).
      Columns:
        1: Last Input Frame (t=12 observation context)
        2: Ground Truth VIL
        3: Persistence Forecast
        4: Model Forecast
        5: Absolute Error Map (|pred - target| * mask)
        6 (optional): Ground Truth Pattern Mask
        7 (optional): Predicted Pattern Mask

    Args:
        input_vil: (T_in, 1, H, W) or (T_in, H, W) input sequence.
        target_vil: (T_out, 1, H, W) or (T_out, H, W) ground truth sequence.
        pred_vil: (T_out, 1, H, W) or (T_out, H, W) predicted sequence.
        persistence_vil: (T_out, 1, H, W) or (T_out, H, W) persistence sequence.
        target_mask: (T_out, 1, H, W) or (T_out, H, W) validity mask sequence.
        target_pattern: Optional (T_out, 1, H, W) target pattern masks.
        pred_pattern: Optional (T_out, 1, H, W) predicted pattern masks or logits.
        event_id: Event ID string for title and filename.
        start_frame: Starting frame index of sample.
        output_dir: Directory to save generated figure.
        split: Split name (e.g., 'source_val', 'target_test').
        lead_times: Frame indices for lead times (default: [2, 5, 8, 11]).
        model_id: Name/ID of the model being evaluated.
        dpi: Resolution of saved figure.

    Returns:
        Path to saved figure.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Convert tensors to numpy
    if isinstance(input_vil, torch.Tensor):
        input_vil = input_vil.detach().cpu().numpy()
    if isinstance(target_vil, torch.Tensor):
        target_vil = target_vil.detach().cpu().numpy()
    if isinstance(pred_vil, torch.Tensor):
        pred_vil = pred_vil.detach().cpu().numpy()
    if isinstance(persistence_vil, torch.Tensor):
        persistence_vil = persistence_vil.detach().cpu().numpy()
    if isinstance(target_mask, torch.Tensor):
        target_mask = target_mask.detach().cpu().numpy()
    if target_pattern is not None and isinstance(target_pattern, torch.Tensor):
        target_pattern = target_pattern.detach().cpu().numpy()
    if pred_pattern is not None and isinstance(pred_pattern, torch.Tensor):
        pred_pattern = pred_pattern.detach().cpu().numpy()

    # Squeeze channel dim if present: (T, 1, H, W) -> (T, H, W)
    if input_vil.ndim == 4:
        input_vil = input_vil[:, 0]
    if target_vil.ndim == 4:
        target_vil = target_vil[:, 0]
    if pred_vil.ndim == 4:
        pred_vil = pred_vil[:, 0]
    if persistence_vil.ndim == 4:
        persistence_vil = persistence_vil[:, 0]
    if target_mask.ndim == 4:
        target_mask = target_mask[:, 0]
    if target_pattern is not None and target_pattern.ndim == 4:
        target_pattern = target_pattern[:, 0]
    if pred_pattern is not None and pred_pattern.ndim == 4:
        pred_pattern = pred_pattern[:, 0]

    has_pattern = pred_pattern is not None or target_pattern is not None
    num_cols = 7 if has_pattern else 5
    num_rows = len(lead_times)

    col_titles = [
        "Last Input (t=0)",
        "Ground Truth VIL",
        "Persistence (E0)",
        f"{model_id} Pred",
        "Absolute Error",
    ]
    if has_pattern:
        col_titles.extend(["GT Pattern", "Pred Pattern"])

    # Setup figure
    fig, axes = plt.subplots(
        num_rows, num_cols, figsize=(3.2 * num_cols, 3.0 * num_rows), squeeze=False
    )
    fig.suptitle(
        f"Forecast Comparison — Event: {event_id} (Frame {start_frame}) [{split}] — Model: {model_id}",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    # Setup colormaps
    cmap_vil = plt.get_cmap("turbo").copy()
    if hasattr(cmap_vil, "with_extremes"):
        cmap_vil = cmap_vil.with_extremes(bad="lightgray")
    else:
        cmap_vil.set_bad(color="lightgray")

    cmap_err = plt.get_cmap("Reds").copy()
    if hasattr(cmap_err, "with_extremes"):
        cmap_err = cmap_err.with_extremes(bad="lightgray")
    else:
        cmap_err.set_bad(color="lightgray")

    cmap_pat = plt.get_cmap("gray_r").copy()
    if hasattr(cmap_pat, "with_extremes"):
        cmap_pat = cmap_pat.with_extremes(bad="lightgray")
    else:
        cmap_pat.set_bad(color="lightgray")

    # Context: last input frame
    last_input = input_vil[-1]

    for row_idx, frame_idx in enumerate(lead_times):
        lead_time_min = (frame_idx + 1) * 5

        gt = target_vil[frame_idx]
        pers = persistence_vil[frame_idx]
        pred = pred_vil[frame_idx]
        mask = target_mask[frame_idx] > 0.5

        # Mask invalid pixels for visualization
        masked_gt = np.ma.masked_where(~mask, gt)
        masked_pers = np.ma.masked_where(~mask, pers)
        masked_pred = np.ma.masked_where(~mask, pred)

        abs_err = np.abs(pred - gt)
        masked_err = np.ma.masked_where(~mask, abs_err)

        # Col 0: Last Input Frame
        axes[row_idx, 0].imshow(last_input, cmap=cmap_vil, vmin=0.0, vmax=1.0, origin="lower")
        axes[row_idx, 0].set_ylabel(f"+{lead_time_min} min", fontsize=11, fontweight="bold")

        # Col 1: Ground Truth
        axes[row_idx, 1].imshow(masked_gt, cmap=cmap_vil, vmin=0.0, vmax=1.0, origin="lower")

        # Col 2: Persistence
        axes[row_idx, 2].imshow(masked_pers, cmap=cmap_vil, vmin=0.0, vmax=1.0, origin="lower")

        # Col 3: Model Pred
        axes[row_idx, 3].imshow(masked_pred, cmap=cmap_vil, vmin=0.0, vmax=1.0, origin="lower")

        # Col 4: Absolute Error
        axes[row_idx, 4].imshow(masked_err, cmap=cmap_err, vmin=0.0, vmax=0.5, origin="lower")

        # Optional Pattern Columns
        if has_pattern:
            if target_pattern is not None:
                gt_pat = target_pattern[frame_idx]
                masked_gt_pat = np.ma.masked_where(~mask, gt_pat > 0.5)
                axes[row_idx, 5].imshow(masked_gt_pat, cmap=cmap_pat, vmin=0, vmax=1, origin="lower")
            else:
                axes[row_idx, 5].axis("off")

            if pred_pattern is not None:
                p_pat = pred_pattern[frame_idx]
                # If logits, apply sigmoid; else assume probabilities/binary
                if p_pat.min() < 0.0 or p_pat.max() > 1.0:
                    p_bin = 1.0 / (1.0 + np.exp(-p_pat)) > 0.5
                else:
                    p_bin = p_pat > 0.5
                masked_p_pat = np.ma.masked_where(~mask, p_bin)
                axes[row_idx, 6].imshow(masked_p_pat, cmap=cmap_pat, vmin=0, vmax=1, origin="lower")
            else:
                axes[row_idx, 6].axis("off")

        # Set headers on top row
        if row_idx == 0:
            for col_idx, title in enumerate(col_titles):
                axes[row_idx, col_idx].set_title(title, fontsize=11, fontweight="semibold", pad=6)

        # Clean axis ticks
        for col_idx in range(num_cols):
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])

    plt.tight_layout()
    filename = f"{split}_{model_id}_{event_id}_f{start_frame}.png"
    save_path = out_dir / filename
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_probabilistic_forecast_comparison(
    input_vil: torch.Tensor | np.ndarray,
    target_vil: torch.Tensor | np.ndarray,
    ensemble_mean: torch.Tensor | np.ndarray,
    ensemble_spread: torch.Tensor | np.ndarray,
    target_mask: torch.Tensor | np.ndarray,
    event_id: str = "unknown",
    start_frame: int = 0,
    output_dir: str | Path = "outputs/figures",
    split: str = "eval",
    lead_times: Sequence[int] = (2, 5, 8, 11),
    model_id: str = "E3_probabilistic",
    dpi: int = 150,
) -> Path:
    """Save a multi-panel probabilistic forecast comparison figure across multiple lead times.

    Columns:
      1: Observation Context (t=0)
      2: Ground Truth VIL
      3: Ensemble Mean Forecast
      4: Absolute Error Map (|mean - target| * mask)
      5: Ensemble Spread / Spatial Uncertainty Map (std dev across ensemble)

    Args:
        input_vil: (T_in, 1, H, W) or (T_in, H, W) input sequence.
        target_vil: (T_out, 1, H, W) or (T_out, H, W) ground truth sequence.
        ensemble_mean: (T_out, 1, H, W) or (T_out, H, W) ensemble mean sequence.
        ensemble_spread: (T_out, 1, H, W) or (T_out, H, W) ensemble std dev sequence.
        target_mask: (T_out, 1, H, W) or (T_out, H, W) validity mask sequence.
        event_id: Event ID string for title and filename.
        start_frame: Starting frame index of sample.
        output_dir: Directory to save generated figure.
        split: Split name (e.g., 'source_val', 'target_test').
        lead_times: Frame indices for lead times (default: [2, 5, 8, 11]).
        model_id: Name/ID of the model being evaluated.
        dpi: Resolution of saved figure.

    Returns:
        Path to saved figure.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(input_vil, torch.Tensor):
        input_vil = input_vil.detach().cpu().numpy()
    if isinstance(target_vil, torch.Tensor):
        target_vil = target_vil.detach().cpu().numpy()
    if isinstance(ensemble_mean, torch.Tensor):
        ensemble_mean = ensemble_mean.detach().cpu().numpy()
    if isinstance(ensemble_spread, torch.Tensor):
        ensemble_spread = ensemble_spread.detach().cpu().numpy()
    if isinstance(target_mask, torch.Tensor):
        target_mask = target_mask.detach().cpu().numpy()

    if input_vil.ndim == 4:
        input_vil = input_vil[:, 0]
    if target_vil.ndim == 4:
        target_vil = target_vil[:, 0]
    if ensemble_mean.ndim == 4:
        ensemble_mean = ensemble_mean[:, 0]
    if ensemble_spread.ndim == 4:
        ensemble_spread = ensemble_spread[:, 0]
    if target_mask.ndim == 4:
        target_mask = target_mask[:, 0]

    num_cols = 5
    num_rows = len(lead_times)

    col_titles = [
        "Observation (t=0)",
        "Ground Truth VIL",
        f"Ensemble Mean ({model_id})",
        "Absolute Error",
        "Ensemble Spread (Uncertainty)",
    ]

    fig, axes = plt.subplots(
        num_rows, num_cols, figsize=(3.2 * num_cols, 3.0 * num_rows), squeeze=False
    )
    fig.suptitle(
        f"Probabilistic Forecast — Event: {event_id} (Frame {start_frame}) [{split}] — {model_id}",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    cmap_vil = plt.get_cmap("turbo").copy()
    if hasattr(cmap_vil, "with_extremes"):
        cmap_vil = cmap_vil.with_extremes(bad="lightgray")
    else:
        cmap_vil.set_bad(color="lightgray")

    cmap_spread = plt.get_cmap("magma").copy()
    if hasattr(cmap_spread, "with_extremes"):
        cmap_spread = cmap_spread.with_extremes(bad="lightgray")
    else:
        cmap_spread.set_bad(color="lightgray")

    obs_last = np.ma.masked_invalid(input_vil[-1])

    for row_idx, lt_idx in enumerate(lead_times):
        lt_min = (lt_idx + 1) * 5
        mask_t = target_mask[lt_idx] > 0.5
        tgt_t = np.ma.masked_where(~mask_t, target_vil[lt_idx])
        mean_t = np.ma.masked_where(~mask_t, ensemble_mean[lt_idx])
        err_t = np.ma.masked_where(~mask_t, np.abs(ensemble_mean[lt_idx] - target_vil[lt_idx]))
        spread_t = np.ma.masked_where(~mask_t, ensemble_spread[lt_idx])

        # Col 0: Observation
        ax0 = axes[row_idx, 0]
        ax0.imshow(obs_last, cmap=cmap_vil, vmin=0.0, vmax=1.0, origin="upper")
        ax0.set_ylabel(f"+{lt_min} min (t={lt_idx+1})", fontsize=11, fontweight="bold")
        if row_idx == 0:
            ax0.set_title(col_titles[0], fontsize=10, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Col 1: Ground Truth
        ax1 = axes[row_idx, 1]
        ax1.imshow(tgt_t, cmap=cmap_vil, vmin=0.0, vmax=1.0, origin="upper")
        if row_idx == 0:
            ax1.set_title(col_titles[1], fontsize=10, fontweight="bold")
        ax1.set_xticks([])
        ax1.set_yticks([])

        # Col 2: Ensemble Mean
        ax2 = axes[row_idx, 2]
        ax2.imshow(mean_t, cmap=cmap_vil, vmin=0.0, vmax=1.0, origin="upper")
        if row_idx == 0:
            ax2.set_title(col_titles[2], fontsize=10, fontweight="bold")
        ax2.set_xticks([])
        ax2.set_yticks([])

        # Col 3: Absolute Error
        ax3 = axes[row_idx, 3]
        ax3.imshow(err_t, cmap="Reds", vmin=0.0, vmax=0.5, origin="upper")
        if row_idx == 0:
            ax3.set_title(col_titles[3], fontsize=10, fontweight="bold")
        ax3.set_xticks([])
        ax3.set_yticks([])

        # Col 4: Ensemble Spread
        ax4 = axes[row_idx, 4]
        ax4.imshow(spread_t, cmap=cmap_spread, vmin=0.0, vmax=0.25, origin="upper")
        if row_idx == 0:
            ax4.set_title(col_titles[4], fontsize=10, fontweight="bold")
        ax4.set_xticks([])
        ax4.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig_filename = f"prob_forecast_{split}_{event_id}_f{start_frame}_{model_id}.png"
    out_path = out_dir / fig_filename
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_training_curves(
    log_csv_path: str | Path,
    output_path: str | Path,
    model_name: str = "Model",
) -> Path:
    """Plot training and validation loss curves from a training log CSV file.

    Generates a multi-panel figure showing:
      1. Total loss (train vs val)
      2. Forecast loss (train vs val)
      3. Pattern loss (train vs val, if present)
      4. Learning rate schedule

    Args:
        log_csv_path: Path to train_log.csv.
        output_path: Path to save generated plot PNG.
        model_name: Model title name.

    Returns:
        Path to saved plot file.
    """
    csv_file = Path(log_csv_path)
    if not csv_file.is_file():
        raise FileNotFoundError(f"Training log not found: {csv_file}")

    df = pd.read_csv(csv_file)
    epochs = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)

    has_pattern = "train_pattern_loss" in df.columns and (df["train_pattern_loss"] > 0).any()
    has_kl = "train_kl_loss" in df.columns and (df["train_kl_loss"] > 0).any()

    num_subplots = 3 + int(has_pattern) + int(has_kl)
    fig, axes = plt.subplots(1, num_subplots, figsize=(4.8 * num_subplots, 4.2))
    fig.suptitle(f"Training Progression — {model_name}", fontsize=13, fontweight="bold")

    # 1. Total loss
    train_total_col = "train_loss" if "train_loss" in df.columns else "train_total_loss"
    val_total_col = "val_loss" if "val_loss" in df.columns else "val_total_loss"

    if train_total_col in df.columns:
        axes[0].plot(epochs, df[train_total_col], label="Train Total", color="#1f77b4", lw=1.8)
    if val_total_col in df.columns:
        axes[0].plot(epochs, df[val_total_col], label="Val Total", color="#ff7f0e", lw=1.8, linestyle="--")
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    # 2. Forecast loss
    axes[1].plot(epochs, df["train_forecast_loss"], label="Train Forecast", color="#2ca02c", lw=1.8)
    if "val_forecast_loss" in df.columns:
        axes[1].plot(epochs, df["val_forecast_loss"], label="Val Forecast", color="#d62728", lw=1.8, linestyle="--")
    axes[1].set_title("Forecast Loss (Masked MAE)")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()

    cur_idx = 2
    # 3. Optional Pattern loss
    if has_pattern:
        axes[cur_idx].plot(epochs, df["train_pattern_loss"], label="Train Pattern", color="#9467bd", lw=1.8)
        if "val_pattern_loss" in df.columns:
            axes[cur_idx].plot(epochs, df["val_pattern_loss"], label="Val Pattern", color="#8c564b", lw=1.8, linestyle="--")
        axes[cur_idx].set_title("Pattern Loss (BCE + Dice)")
        axes[cur_idx].set_xlabel("Epoch")
        axes[cur_idx].grid(True, linestyle=":", alpha=0.6)
        axes[cur_idx].legend()
        cur_idx += 1

    # 4. Optional KL Divergence loss
    if has_kl:
        axes[cur_idx].plot(epochs, df["train_kl_loss"], label="Train KL", color="#e377c2", lw=1.8)
        if "val_kl_loss" in df.columns:
            axes[cur_idx].plot(epochs, df["val_kl_loss"], label="Val KL", color="#17becf", lw=1.8, linestyle="--")
        axes[cur_idx].set_title("KL Divergence Loss")
        axes[cur_idx].set_xlabel("Epoch")
        axes[cur_idx].grid(True, linestyle=":", alpha=0.6)
        axes[cur_idx].legend()
        cur_idx += 1

    # 5. Learning Rate
    if "lr" in df.columns:
        axes[cur_idx].plot(epochs, df["lr"], label="Learning Rate", color="#bcbd22", lw=1.8)
        axes[cur_idx].set_title("Learning Rate")
        axes[cur_idx].set_xlabel("Epoch")
        axes[cur_idx].set_yscale("log")
        axes[cur_idx].grid(True, linestyle=":", alpha=0.6)
        axes[cur_idx].legend()

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_lead_time_comparison(
    metrics_df_or_path: str | Path | pd.DataFrame,
    output_path: str | Path,
    metric: str = "csi",
    threshold: int | float = 74,
) -> Path:
    """Plot metric vs. lead time comparing multiple models.

    Args:
        metrics_df_or_path: DataFrame or path to aggregated CSV.
        output_path: Path to save figure.
        metric: Column name to plot ('csi', 'mae', 'rmse', etc.).
        threshold: VIL threshold filter for contingency metrics (e.g., 74).

    Returns:
        Path to saved figure.
    """
    if isinstance(metrics_df_or_path, (str, Path)):
        df = pd.read_csv(metrics_df_or_path)
    else:
        df = metrics_df_or_path.copy()

    # Filter by threshold if metric is contingency-based
    if metric.lower() in ("csi", "pod", "far") and "threshold" in df.columns:
        df = df[np.isclose(df["threshold"], float(threshold))]

    col_mean = f"{metric}_mean" if f"{metric}_mean" in df.columns else metric
    col_std = f"{metric}_std" if f"{metric}_std" in df.columns else None

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {
        "E0_persistence": "#7f7f7f",
        "E1_convlstm_baseline": "#1f77b4",
        "E2_pattern_aware": "#2ca02c",
        "E3_probabilistic": "#9467bd",
    }

    for model_name, group in df.groupby("model"):
        sorted_grp = group.sort_values("lead_time_min")
        x = sorted_grp["lead_time_min"]
        y = sorted_grp[col_mean]
        c = colors.get(str(model_name), None)

        ax.plot(x, y, marker="o", label=str(model_name), color=c, lw=2)
        if col_std and col_std in sorted_grp.columns:
            err = sorted_grp[col_std].fillna(0.0)
            ax.fill_between(x, y - err, y + err, color=c, alpha=0.15)

    metric_label = metric.upper() if metric.lower() in ("csi", "mae", "rmse", "pod", "far") else metric
    title = f"{metric_label} vs. Lead Time"
    if metric.lower() in ("csi", "pod", "far"):
        title += f" (VIL Threshold = {threshold})"

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Lead Time (minutes)", fontsize=11)
    ax.set_ylabel(metric_label, fontsize=11)
    ax.set_xticks(sorted(df["lead_time_min"].unique()))
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(frameon=True)

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_cross_region_comparison(
    source_df_or_path: str | Path | pd.DataFrame,
    target_df_or_path: str | Path | pd.DataFrame,
    output_path: str | Path,
    metric: str = "csi",
    threshold: int | float = 74,
    lead_time_min: int = 30,
) -> Path:
    """Grouped bar chart comparing source vs target performance for each model.

    Visualizes the cross-region generalization gap.

    Args:
        source_df_or_path: Aggregated source metrics DataFrame or CSV path.
        target_df_or_path: Aggregated target metrics DataFrame or CSV path.
        output_path: Path to save figure.
        metric: Metric to plot ('csi', 'mae', 'rmse').
        threshold: VIL threshold filter.
        lead_time_min: Lead time in minutes to filter.

    Returns:
        Path to saved figure.
    """
    s_df = pd.read_csv(source_df_or_path) if isinstance(source_df_or_path, (str, Path)) else source_df_or_path.copy()
    t_df = pd.read_csv(target_df_or_path) if isinstance(target_df_or_path, (str, Path)) else target_df_or_path.copy()

    # Filter
    if "lead_time_min" in s_df.columns:
        s_df = s_df[s_df["lead_time_min"] == lead_time_min]
        t_df = t_df[t_df["lead_time_min"] == lead_time_min]

    if metric.lower() in ("csi", "pod", "far") and "threshold" in s_df.columns:
        s_df = s_df[np.isclose(s_df["threshold"], float(threshold))]
        t_df = t_df[np.isclose(t_df["threshold"], float(threshold))]

    col_mean = f"{metric}_mean" if f"{metric}_mean" in s_df.columns else metric

    # Get models common to both
    models = sorted(list(set(s_df["model"]).intersection(set(t_df["model"]))))
    if not models:
        models = sorted(list(set(s_df["model"]).union(set(t_df["model"]))))

    source_vals = []
    target_vals = []
    for m in models:
        s_sub = s_df[s_df["model"] == m]
        t_sub = t_df[t_df["model"] == m]
        s_v = s_sub[col_mean].values[0] if len(s_sub) > 0 else 0.0
        t_v = t_sub[col_mean].values[0] if len(t_sub) > 0 else 0.0
        source_vals.append(s_v)
        target_vals.append(t_v)

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, source_vals, width, label="Source Region (Kansas)", color="#1f77b4", alpha=0.85)
    ax.bar(x + width / 2, target_vals, width, label="Target Region (Tennessee)", color="#ff7f0e", alpha=0.85)

    metric_name = metric.upper()
    ax.set_title(
        f"Cross-Region Generalization ({metric_name} @ +{lead_time_min}min, Thresh={threshold})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylabel(metric_name, fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right", fontsize=10)
    ax.legend(frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6, axis="y")

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_generalization_gap(
    comparison_df_or_path: str | Path | pd.DataFrame,
    output_path: str | Path,
    metric: str = "csi",
    threshold: int | float = 74,
) -> Path:
    """Plot generalization gap Delta = source - target across models and lead times.

    Args:
        comparison_df_or_path: DataFrame or CSV with columns 'model', 'lead_time_min', 'delta_{metric}'.
        output_path: Path to save figure.
        metric: Metric name.
        threshold: Threshold label.

    Returns:
        Path to saved figure.
    """
    df = (
        pd.read_csv(comparison_df_or_path)
        if isinstance(comparison_df_or_path, (str, Path))
        else comparison_df_or_path.copy()
    )

    gap_col = f"delta_{metric}"
    if gap_col not in df.columns:
        raise ValueError(f"Column '{gap_col}' not found in comparison DataFrame")

    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name, grp in df.groupby("model"):
        sorted_grp = grp.sort_values("lead_time_min")
        ax.plot(
            sorted_grp["lead_time_min"],
            sorted_grp[gap_col],
            marker="s",
            lw=2,
            label=f"{model_name} (Gap)",
        )

    ax.axhline(0, color="black", linestyle="--", alpha=0.5)
    ax.set_title(
        f"Generalization Gap Δ ({metric.upper()} Source - Target) @ Thresh={threshold}\n(Lower Δ = Better Generalization)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Lead Time (minutes)", fontsize=11)
    ax.set_ylabel(f"Δ {metric.upper()} (Source - Target)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(frameon=True)

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
