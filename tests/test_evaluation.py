"""Unit and integration smoke tests for Step 5 (Evaluation & Visualization)."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluate import evaluate_model, generate_comparison_report
from src.metrics.pixel_metrics import compute_metrics_by_lead_time, masked_mae
from src.models import PersistenceModel
from src.utils.visualization import (
    plot_cross_region_comparison,
    plot_generalization_gap,
    plot_lead_time_comparison,
    plot_training_curves,
    save_forecast_comparison,
)


def test_persistence_output() -> None:
    """PersistenceModel repeats the last observed frame across all forecast steps."""
    model = PersistenceModel(forecast_frames=12)
    B, T_in, C, H, W = 2, 12, 1, 32, 32
    x = torch.rand(B, T_in, C, H, W)

    out = model(x)
    assert "pred_vil" in out
    pred = out["pred_vil"]
    assert pred.shape == (B, 12, C, H, W)

    last_frame = x[:, -1:]
    for t in range(12):
        assert torch.allclose(pred[:, t : t + 1], last_frame)


def test_persistence_metrics() -> None:
    """Persistence MAE at t=0 is zero when target is identical to last input frame."""
    last_frame = np.random.uniform(0.0, 1.0, (32, 32)).astype(np.float32)
    target_frame = last_frame.copy()
    mask = np.ones((32, 32), dtype=np.float32)

    mae = masked_mae(last_frame, target_frame, mask)
    assert mae == pytest.approx(0.0, abs=1e-6)


def test_lead_time_mapping() -> None:
    """Frame index 2 -> 15 min, 5 -> 30 min, 8 -> 45 min, 11 -> 60 min."""
    frame_indices = [2, 5, 8, 11]
    expected_minutes = [15, 30, 45, 60]

    computed = [(idx + 1) * 5 for idx in frame_indices]
    assert computed == expected_minutes


def test_visualization_saves_file() -> None:
    """save_forecast_comparison creates a valid PNG file > 0 bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        T, H, W = 12, 32, 32
        input_vil = np.random.uniform(0.0, 1.0, (T, 1, H, W)).astype(np.float32)
        target_vil = np.random.uniform(0.0, 1.0, (T, 1, H, W)).astype(np.float32)
        pred_vil = np.random.uniform(0.0, 1.0, (T, 1, H, W)).astype(np.float32)
        pers_vil = np.random.uniform(0.0, 1.0, (T, 1, H, W)).astype(np.float32)
        mask = np.ones((T, 1, H, W), dtype=np.float32)
        gt_pat = (target_vil > 0.5).astype(np.float32)
        pred_pat = (pred_vil > 0.5).astype(np.float32)

        out_file = save_forecast_comparison(
            input_vil=input_vil,
            target_vil=target_vil,
            pred_vil=pred_vil,
            persistence_vil=pers_vil,
            target_mask=mask,
            target_pattern=gt_pat,
            pred_pattern=pred_pat,
            event_id="TEST001",
            start_frame=0,
            output_dir=tmpdir,
            split="test_split",
            lead_times=[2, 5, 8, 11],
            model_id="TestModel",
        )

        assert Path(out_file).is_file()
        assert Path(out_file).stat().st_size > 0


def test_plot_training_curves() -> None:
    """plot_training_curves creates a valid plot from mock train_log CSV."""
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "train_log.csv"
        df = pd.DataFrame(
            {
                "epoch": [1, 2, 3],
                "train_total_loss": [0.5, 0.4, 0.3],
                "val_total_loss": [0.55, 0.45, 0.35],
                "train_forecast_loss": [0.3, 0.25, 0.2],
                "val_forecast_loss": [0.35, 0.30, 0.25],
                "train_pattern_loss": [0.2, 0.15, 0.1],
                "val_pattern_loss": [0.2, 0.15, 0.1],
                "lr": [1e-3, 1e-3, 5e-4],
            }
        )
        df.to_csv(csv_path, index=False)

        out_png = Path(tmpdir) / "curves.png"
        plot_training_curves(csv_path, out_png, "MockModel")
        assert out_png.is_file()
        assert out_png.stat().st_size > 0


def test_generalization_gap_computation() -> None:
    """Generalization gap = source_csi - target_csi is computed accurately."""
    with tempfile.TemporaryDirectory() as tmpdir:
        m_dir = Path(tmpdir) / "metrics"
        out_dir = Path(tmpdir) / "figures"
        m_dir.mkdir(parents=True)
        out_dir.mkdir(parents=True)

        # Mock source aggregated
        s_df = pd.DataFrame(
            [
                {
                    "model": "E1_convlstm_baseline",
                    "lead_time_frame": 5,
                    "lead_time_min": 30,
                    "threshold": 74.0,
                    "mae_mean": 0.05,
                    "mae_std": 0.01,
                    "rmse_mean": 0.10,
                    "rmse_std": 0.02,
                    "csi_mean": 0.60,
                    "csi_std": 0.05,
                    "pod_mean": 0.70,
                    "far_mean": 0.20,
                    "split": "source_val",
                }
            ]
        )
        # Mock target aggregated (with drop in CSI and rise in MAE)
        t_df = pd.DataFrame(
            [
                {
                    "model": "E1_convlstm_baseline",
                    "lead_time_frame": 5,
                    "lead_time_min": 30,
                    "threshold": 74.0,
                    "mae_mean": 0.08,
                    "mae_std": 0.01,
                    "rmse_mean": 0.14,
                    "rmse_std": 0.02,
                    "csi_mean": 0.45,
                    "csi_std": 0.05,
                    "pod_mean": 0.55,
                    "far_mean": 0.30,
                    "split": "target_test",
                }
            ]
        )

        s_df.to_csv(m_dir / "source_val_aggregated.csv", index=False)
        t_df.to_csv(m_dir / "target_test_aggregated.csv", index=False)

        merged = generate_comparison_report(
            metrics_dir=m_dir,
            output_dir=out_dir,
            log_dir_e1=tmpdir,
            log_dir_e2=tmpdir,
        )

        assert "delta_csi" in merged.columns
        assert "delta_mae" in merged.columns
        assert merged.iloc[0]["delta_csi"] == pytest.approx(0.60 - 0.45, abs=1e-5)
        assert merged.iloc[0]["delta_mae"] == pytest.approx(0.08 - 0.05, abs=1e-5)


def test_evaluation_event_ids_and_csv() -> None:
    """Running evaluate on source_val with existing checkpoint creates CSVs with correct event IDs."""
    ckpt_path = Path("outputs/checkpoints/E1_baseline/best_checkpoint.pt")
    if not ckpt_path.is_file():
        pytest.skip("E1 checkpoint not found, skipping evaluation integration test.")

    with tempfile.TemporaryDirectory() as tmpdir:
        m_dir = Path(tmpdir) / "metrics"
        f_dir = Path(tmpdir) / "figures"

        res_df, agg_df = evaluate_model(
            config_path="configs/baseline_e1.yaml",
            split="source_val",
            checkpoint_path=ckpt_path,
            num_visualizations=1,
            metrics_dir=m_dir,
            figures_dir=f_dir,
        )

        assert not res_df.empty
        assert not agg_df.empty
        assert (m_dir / "source_val_per_sample.csv").is_file()
        assert (m_dir / "source_val_aggregated.csv").is_file()

        # Check event IDs are from source_val
        manifest = pd.read_csv("manifests/source_val.csv")
        expected_ids = set(manifest["event_id"].astype(str))
        found_ids = set(res_df["event_id"].astype(str))
        assert found_ids.issubset(expected_ids)
