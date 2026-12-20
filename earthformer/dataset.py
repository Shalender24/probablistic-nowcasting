"""Data Engine for Earthformer: SEVIR Fast HDF5 Dataset and DataLoader.

Reads pre-chunked HDF5 sequences and split manifests, outputting PyTorch tensors
ready for space-time transformer training and evaluation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


def preprocess_window(
    raw_window: np.ndarray,
    pattern_threshold: int = 74,
    sentinel: int = 255,
    scale: float = 254.0,
) -> dict[str, np.ndarray]:
    """Preprocess raw uint8 VIL array (H, W, T) -> normalized tensors (T, 1, H, W)."""
    # raw_window is uint8 of shape (H, W, T)
    H, W, T = raw_window.shape

    # 1. Binary validity mask (1 for valid radar, 0 for missing sentinel 255)
    valid_mask = (raw_window != sentinel).astype(np.float32)

    # 2. Convective storm core binary mask (>= pattern_threshold, default 74 (~35 dBZ))
    pattern_mask = ((raw_window >= pattern_threshold) & (valid_mask > 0.5)).astype(np.float32)

    # 3. Normalized VIL values [0.0, 1.0]
    vil_clean = np.where(raw_window == sentinel, 0, raw_window).astype(np.float32)
    vil_norm = np.clip(vil_clean / scale, 0.0, 1.0)

    # Reshape from (H, W, T) to (T, 1, H, W)
    vil_norm = np.ascontiguousarray(np.transpose(vil_norm, (2, 0, 1))[:, np.newaxis, :, :])
    valid_mask = np.ascontiguousarray(np.transpose(valid_mask, (2, 0, 1))[:, np.newaxis, :, :])
    pattern_mask = np.ascontiguousarray(np.transpose(pattern_mask, (2, 0, 1))[:, np.newaxis, :, :])

    return {
        "vil": vil_norm,
        "mask": valid_mask,
        "pattern": pattern_mask,
    }


class EarthformerSEVIRDataset(Dataset):
    """Dataset for training/evaluating Earthformer on SEVIR VIL data."""

    def __init__(
        self,
        h5_path: str | Path,
        manifest_path: str | Path,
        input_frames: int = 12,
        forecast_frames: int = 12,
        stride: int = 6,
        pattern_threshold: int = 74,
        sentinel: int = 255,
        normalize_scale: float = 254.0,
    ) -> None:
        super().__init__()
        self.h5_path = Path(h5_path)
        self.manifest_path = Path(manifest_path)
        self.input_frames = input_frames
        self.forecast_frames = forecast_frames
        self.window_size = input_frames + forecast_frames
        self.stride = stride
        self.pattern_threshold = pattern_threshold
        self.sentinel = sentinel
        self.normalize_scale = normalize_scale

        if not self.h5_path.exists():
            raise FileNotFoundError(f"HDF5 dataset not found: {self.h5_path}")
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        self.manifest_df = pd.read_csv(self.manifest_path)

        # Build index map: list of (event_id, h5_index, start_frame, region)
        self.samples: list[tuple[str, int, int, str]] = []
        total_event_frames = 49  # Standard SEVIR event frame count
        num_windows_per_event = (total_event_frames - self.window_size) // self.stride + 1

        for _, row in self.manifest_df.iterrows():
            eid = str(row["event_id"])
            h5_idx = int(row["h5_index"])
            region = str(row["region"]) if "region" in row else "unknown"
            for w in range(num_windows_per_event):
                start_frame = w * self.stride
                self.samples.append((eid, h5_idx, start_frame, region))

        self._h5_file: h5py.File | None = None

    def _get_h5(self) -> h5py.File:
        if self._h5_file is None:
            self._h5_file = h5py.File(self.h5_path, "r")
        return self._h5_file

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        event_id, h5_idx, start_frame, region = self.samples[idx]
        h5 = self._get_h5()

        # Slice raw temporal window: (H, W, window_size)
        raw_window = h5["vil"][h5_idx, :, :, start_frame : start_frame + self.window_size]

        processed = preprocess_window(
            raw_window,
            pattern_threshold=self.pattern_threshold,
            sentinel=self.sentinel,
            scale=self.normalize_scale,
        )

        vil_all = processed["vil"]          # (24, 1, H, W)
        mask_all = processed["mask"]        # (24, 1, H, W)
        pattern_all = processed["pattern"]  # (24, 1, H, W)

        input_vil = torch.from_numpy(vil_all[:self.input_frames]).float()
        input_mask = torch.from_numpy(mask_all[:self.input_frames]).float()

        target_slice = slice(self.input_frames, self.input_frames + self.forecast_frames)
        target_vil = torch.from_numpy(vil_all[target_slice]).float()
        target_mask = torch.from_numpy(mask_all[target_slice]).float()
        target_pattern = torch.from_numpy(pattern_all[target_slice]).float()

        return {
            "input_vil": input_vil,
            "input_mask": input_mask,
            "target_vil": target_vil,
            "target_mask": target_mask,
            "target_pattern": target_pattern,
            "event_id": event_id,
            "start_frame": start_frame,
            "region": region,
        }


def build_dataloader(
    h5_path: str | Path,
    manifest_path: str | Path,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 2,
    stride: int = 6,
    pin_memory: bool = True,
) -> DataLoader:
    """Build a PyTorch DataLoader for Earthformer."""
    dataset = EarthformerSEVIRDataset(
        h5_path=h5_path,
        manifest_path=manifest_path,
        stride=stride,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
