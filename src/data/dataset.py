"""PyTorch Dataset and DataLoader creation for SEVIR VIL data.

Extracts temporal sliding windows (12 historical input -> 12 forecast target)
from 49-frame event sequences with aligned masks and pattern pseudo-labels.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.split import load_split_manifest
from src.data.transforms import preprocess_event_sequence

logger = logging.getLogger(__name__)


class SEVIRDataset(Dataset):
    """PyTorch Dataset for SEVIR VIL sequences with sliding window extraction.

    Each sample is a (12-input, 12-target) pair extracted from a 49-frame event,
    returning preprocessed VIL tensors, validity masks, and pattern pseudo-labels.
    """

    def __init__(
        self,
        h5_path: str | Path,
        manifest_path: str | Path,
        input_frames: int = 12,
        forecast_frames: int = 12,
        img_size: tuple[int, int] = (256, 256),
        stride: int = 2,
        pattern_threshold: int = 74,
        sentinel: int = 255,
        normalize_scale: float = 254.0,
    ) -> None:
        """Initialize SEVIRDataset.

        Args:
            h5_path: Path to HDF5 file containing 'id' and 'vil' datasets.
            manifest_path: Path to split manifest CSV (e.g., manifests/source_train.csv).
            input_frames: Number of historical input frames (default: 12).
            forecast_frames: Number of future target frames to predict (default: 12).
            img_size: Target spatial resolution (new_H, new_W) (default: 256, 256).
            stride: Temporal step between consecutive windows (train: 2, eval: 12).
            pattern_threshold: Raw VIL threshold for storm cells (default: 74).
            sentinel: Missing data sentinel value (default: 255).
            normalize_scale: Divisor for VIL normalization (default: 254.0).
        """
        super().__init__()
        self.h5_path = Path(h5_path)
        self.manifest_path = Path(manifest_path)
        self.input_frames = input_frames
        self.forecast_frames = forecast_frames
        self.window_size = input_frames + forecast_frames
        self.img_size = tuple(img_size)
        self.stride = stride
        self.pattern_threshold = pattern_threshold
        self.sentinel = sentinel
        self.normalize_scale = normalize_scale

        if not self.h5_path.is_file():
            raise FileNotFoundError(f"HDF5 file not found: {self.h5_path}")

        # Load manifest
        self.manifest_df = load_split_manifest(self.manifest_path)
        if len(self.manifest_df) == 0:
            raise ValueError(f"Manifest at {self.manifest_path} is empty.")

        # Validate HDF5 file structure and events
        with h5py.File(self.h5_path, "r") as f:
            if "vil" not in f or "id" not in f:
                raise KeyError(f"HDF5 file {self.h5_path} must contain 'vil' and 'id' datasets.")
            vil_shape = f["vil"].shape  # (N, H, W, T)
            h5_total_events, h_native, w_native, total_frames = vil_shape
            self.total_frames = total_frames

            if total_frames < self.window_size:
                raise ValueError(
                    f"Event length ({total_frames}) is shorter than required window size ({self.window_size})."
                )

            # Read and decode all IDs from HDF5
            raw_ids = f["id"][:]
            h5_ids = [
                eid.decode("utf-8").strip() if isinstance(eid, (bytes, np.bytes_)) else str(eid).strip()
                for eid in raw_ids
            ]

            # Verify all manifest events exist in HDF5 at specified h5_index
            for _, row in self.manifest_df.iterrows():
                eid = str(row["event_id"])
                h5_idx = int(row["h5_index"])
                if h5_idx < 0 or h5_idx >= h5_total_events:
                    raise IndexError(
                        f"Manifest event {eid} has out-of-range h5_index {h5_idx} (total {h5_total_events})."
                    )
                if h5_ids[h5_idx] != eid:
                    raise ValueError(
                        f"Manifest mismatch: h5_index {h5_idx} has event ID '{h5_ids[h5_idx]}', expected '{eid}'."
                    )

        # Build index map: list of (event_id, h5_index, start_frame)
        self.samples: list[tuple[str, int, int]] = []
        num_windows_per_event = (self.total_frames - self.window_size) // self.stride + 1

        for _, row in self.manifest_df.iterrows():
            eid = str(row["event_id"])
            h5_idx = int(row["h5_index"])
            for w in range(num_windows_per_event):
                start_frame = w * self.stride
                self.samples.append((eid, h5_idx, start_frame))

        logger.info(
            "Initialized SEVIRDataset: %d events, %d windows per event, %d total samples (stride=%d).",
            len(self.manifest_df), num_windows_per_event, len(self.samples), self.stride
        )

        # Lazy handle for multiprocessing safety
        self._h5_file: h5py.File | None = None

    def _get_h5(self) -> h5py.File:
        """Return lazy HDF5 file handle per worker process."""
        if self._h5_file is None:
            self._h5_file = h5py.File(self.h5_path, "r")
        return self._h5_file

    def __len__(self) -> int:
        """Return total number of sliding window samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Fetch a single sample sequence by index.

        Returns:
            Dictionary containing:
                "input_vil": Tensor (12, 1, H, W), float32 normalized [0.0, 1.0]
                "input_mask": Tensor (12, 1, H, W), float32 binary validity
                "target_vil": Tensor (12, 1, H, W), float32 normalized [0.0, 1.0]
                "target_mask": Tensor (12, 1, H, W), float32 binary validity
                "target_pattern": Tensor (12, 1, H, W), float32 binary storm cell mask
                "event_id": str, event ID
                "start_frame": int, start frame offset within event
        """
        event_id, h5_idx, start_frame = self.samples[idx]
        h5 = self._get_h5()

        # Slice raw temporal window: (H, W, window_size)
        raw_window = h5["vil"][h5_idx, :, :, start_frame : start_frame + self.window_size]

        # Preprocess sequence -> returns dict of (24, 1, H_new, W_new)
        preprocessed = preprocess_event_sequence(
            vil_raw=raw_window,
            target_size=self.img_size,
            pattern_threshold=self.pattern_threshold,
            sentinel=self.sentinel,
            scale=self.normalize_scale,
        )

        vil_all = preprocessed["vil"]        # (24, 1, H, W)
        mask_all = preprocessed["mask"]      # (24, 1, H, W)
        pattern_all = preprocessed["pattern"]# (24, 1, H, W)

        # Slice into input and target components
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
        }

    def close(self) -> None:
        """Close HDF5 handle if opened."""
        if self._h5_file is not None:
            self._h5_file.close()
            self._h5_file = None

    def __del__(self) -> None:
        self.close()


def create_dataloader(
    h5_path: str | Path,
    manifest_path: str | Path,
    config: dict[str, Any],
    split: str,
    batch_size: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a PyTorch DataLoader for the specified split.

    Args:
        h5_path: Path to HDF5 file.
        manifest_path: Path to split manifest CSV.
        config: Configuration dictionary (can be full config or 'data' sub-dict).
        split: 'train', 'val', or 'test'.
        batch_size: Batch size override (defaults to config value or 4).
        num_workers: Number of DataLoader worker subprocesses (default: 0).
        pin_memory: Whether to pin memory for GPU transfer.

    Returns:
        PyTorch DataLoader instance.
    """
    data_cfg = config.get("data", config)

    input_frames = data_cfg.get("input_frames", 12)
    forecast_frames = data_cfg.get("forecast_frames", 12)
    img_size = tuple(data_cfg.get("img_size", (256, 256)))
    pattern_threshold = data_cfg.get("pattern_threshold", 74)
    sentinel = data_cfg.get("missing_sentinel", 255)
    normalize_scale = data_cfg.get("normalize_scale", 254.0)

    # Determine stride and shuffle by split
    if split == "train":
        stride = data_cfg.get("train_stride", 2)
        shuffle = True
    elif split in ("val", "test"):
        stride = data_cfg.get("eval_stride", 12)
        shuffle = False
    else:
        raise ValueError(f"Unknown split '{split}'. Expected 'train', 'val', or 'test'.")

    if batch_size is None:
        # Check training or evaluation batch sizes in config
        training_cfg = config.get("training", {})
        evaluation_cfg = config.get("evaluation", {})
        if split == "train":
            batch_size = training_cfg.get("batch_size", 4)
        else:
            batch_size = evaluation_cfg.get("batch_size", training_cfg.get("batch_size", 4))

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

    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        # Issue 9 fix: drop incomplete final batch during training so BatchNorm
        # layers never receive a single-sample batch (which produces invalid BN stats).
        drop_last=(split == "train"),
        # Issue 8 fix: keep worker processes alive across epochs to avoid the
        # HDF5 file re-open overhead every epoch when num_workers > 0.
        persistent_workers=(num_workers > 0),
    )
    return loader
