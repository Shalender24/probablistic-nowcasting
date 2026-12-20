"""Comprehensive smoke and unit test suite for the Data Engine.

Tests:
1. Split manifests have no overlap between source_train, source_val, and target_test.
2. Split manifests have correct counts (7, 3, 10).
3. Validity mask correctly marks sentinel 255 as 0.0 and valid data as 1.0.
4. Normalization produces values strictly in [0.0, 1.0] with sentinel as 0.0.
5. Pattern mask respects validity (zero wherever validity mask is zero).
6. Nearest-neighbor resizing strictly preserves binary values {0.0, 1.0}.
7. Dataset yields tensors with exact expected shapes (12, 1, 256, 256).
8. Dataset lengths match mathematical window calculations (91 train, 9 val, 30 test).
9. DataLoader yields batches with correct leading batch dimensions.
10. Zero data leakage across train, val, and test splits.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
import yaml

from src.data.dataset import SEVIRDataset, create_dataloader
from src.data.split import (
    generate_split_manifests,
    load_split_manifest,
    verify_split_integrity,
)
from src.data.transforms import (
    create_validity_mask,
    generate_pattern_mask,
    normalize_vil,
    preprocess_event_sequence,
    resize_frames,
)

# Constants for test paths
CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"
H5_PATH = PROJECT_ROOT / "data" / "processed" / "vil_test_sample.h5"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "raw" / "region_event_candidates.csv"
MANIFEST_DIR = PROJECT_ROOT / "manifests"


def build_manifests():
    """Generate or retrieve manifests using data configuration."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    manifests = generate_split_manifests(
        h5_path=PROJECT_ROOT / cfg["h5_path"],
        candidates_csv=PROJECT_ROOT / cfg["candidates_csv"],
        source_region=cfg.get("source_region", cfg.get("source_regions", "Kansas")),
        target_region=cfg.get("target_region", cfg.get("target_regions", "Tennessee")),
        train_events=cfg["train_events"],
        val_events=cfg["val_events"],
        output_dir=MANIFEST_DIR,
        seed=42,
    )
    return manifests


@pytest.fixture(scope="session")
def ensure_manifests():
    """Ensure manifests are generated before running dataset tests."""
    return build_manifests()


def test_manifests_no_overlap(ensure_manifests):
    """Verify source_train, source_val, and target_test have zero event overlap."""
    train_df = load_split_manifest(MANIFEST_DIR / "source_train.csv")
    val_df = load_split_manifest(MANIFEST_DIR / "source_val.csv")
    test_df = load_split_manifest(MANIFEST_DIR / "target_test.csv")

    train_ids = set(train_df["event_id"])
    val_ids = set(val_df["event_id"])
    test_ids = set(test_df["event_id"])

    assert len(train_ids & val_ids) == 0, f"Train and Val overlap: {train_ids & val_ids}"
    assert len(train_ids & test_ids) == 0, f"Train and Test overlap: {train_ids & test_ids}"
    assert len(val_ids & test_ids) == 0, f"Val and Test overlap: {val_ids & test_ids}"


def test_manifests_correct_counts(ensure_manifests):
    """Verify 7 train, 3 val, and 10 test events."""
    train_df = load_split_manifest(MANIFEST_DIR / "source_train.csv")
    val_df = load_split_manifest(MANIFEST_DIR / "source_val.csv")
    test_df = load_split_manifest(MANIFEST_DIR / "target_test.csv")

    assert len(train_df) == 7, f"Expected 7 train events, got {len(train_df)}"
    assert len(val_df) == 3, f"Expected 3 val events, got {len(val_df)}"
    assert len(test_df) == 10, f"Expected 10 test events, got {len(test_df)}"

    # All train and val should be Kansas, test should be Tennessee
    assert (train_df["region"] == "Kansas").all()
    assert (val_df["region"] == "Kansas").all()
    assert (test_df["region"] == "Tennessee").all()


def test_validity_mask_sentinel():
    """Create a synthetic array with known 255 values, verify mask is 0 at those positions."""
    arr = np.array([
        [0, 50, 255],
        [100, 255, 200],
        [254, 255, 0],
    ], dtype=np.uint8)

    mask = create_validity_mask(arr, sentinel=255)

    assert mask.dtype == np.float32
    assert mask[0, 0] == 1.0
    assert mask[0, 1] == 1.0
    assert mask[0, 2] == 0.0
    assert mask[1, 1] == 0.0
    assert mask[2, 1] == 0.0
    assert mask.sum() == 6.0


def test_normalization_range():
    """Verify normalized VIL is in [0.0, 1.0] and invalid pixels are set to 0.0."""
    arr = np.array([0, 127, 254, 255], dtype=np.uint8)
    norm = normalize_vil(arr, scale=254.0, sentinel=255)

    assert norm.dtype == np.float32
    assert np.all(norm >= 0.0)
    assert np.all(norm <= 1.0)
    assert norm[0] == 0.0
    assert np.isclose(norm[1], 127.0 / 254.0)
    assert norm[2] == 1.0
    assert norm[3] == 0.0  # Sentinel must be zeroed out


def test_pattern_mask_respects_validity():
    """Verify pattern mask is 0 wherever validity mask is 0, even if VIL value is high."""
    vil_norm = np.array([
        [0.1, 0.5, 0.9],
        [0.8, 0.0, 0.4],
    ], dtype=np.float32)

    # Make the top-right high VIL pixel invalid
    validity = np.array([
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ], dtype=np.float32)

    # threshold = 74 / 254.0 approx 0.291
    pattern = generate_pattern_mask(vil_norm, validity, threshold=74, scale=254.0)

    assert pattern.dtype == np.float32
    # Pixel [0, 2] has VIL=0.9 >= threshold, but validity=0 -> MUST be 0.0
    assert pattern[0, 2] == 0.0
    # Pixel [0, 1] has VIL=0.5 >= threshold and validity=1 -> MUST be 1.0
    assert pattern[0, 1] == 1.0
    # Pixel [1, 0] has VIL=0.8 >= threshold and validity=1 -> MUST be 1.0
    assert pattern[1, 0] == 1.0
    # Pixel [0, 0] has VIL=0.1 < threshold -> MUST be 0.0
    assert pattern[0, 0] == 0.0


def test_resize_preserves_binary():
    """Verify nearest-neighbor resize of a binary mask still contains strictly {0.0, 1.0}."""
    rng = np.random.RandomState(123)
    binary_mask = (rng.rand(10, 384, 384) > 0.5).astype(np.float32)

    resized = resize_frames(binary_mask, target_size=(256, 256), mode="nearest")

    assert resized.shape == (10, 256, 256)
    unique_vals = np.unique(resized)
    for val in unique_vals:
        assert val in (0.0, 1.0), f"Unexpected non-binary value after nearest resize: {val}"


def test_dataset_shapes(ensure_manifests):
    """Load one sample from dataset and verify all tensor shapes and types."""
    dataset = SEVIRDataset(
        h5_path=H5_PATH,
        manifest_path=MANIFEST_DIR / "source_train.csv",
        input_frames=12,
        forecast_frames=12,
        img_size=(256, 256),
        stride=2,
        pattern_threshold=74,
    )

    sample = dataset[0]

    expected_shape = (12, 1, 256, 256)
    assert sample["input_vil"].shape == expected_shape
    assert sample["input_mask"].shape == expected_shape
    assert sample["target_vil"].shape == expected_shape
    assert sample["target_mask"].shape == expected_shape
    assert sample["target_pattern"].shape == expected_shape

    import torch
    assert sample["input_vil"].dtype == torch.float32
    assert sample["target_vil"].dtype == torch.float32
    assert sample["input_mask"].dtype == torch.float32
    assert sample["target_mask"].dtype == torch.float32
    assert sample["target_pattern"].dtype == torch.float32

    # Value ranges
    assert (sample["input_vil"] >= 0.0).all() and (sample["input_vil"] <= 1.0).all()
    assert (sample["target_vil"] >= 0.0).all() and (sample["target_vil"] <= 1.0).all()

    # Pattern must be 0 where target_mask is 0
    invalid_mask = (sample["target_mask"] == 0.0)
    assert (sample["target_pattern"][invalid_mask] == 0.0).all()

    dataset.close()


def test_dataset_length(ensure_manifests):
    """Verify dataset length matches expected window count:
    - Train (7 events, stride 2): 7 * ((49-24)//2 + 1) = 7 * 13 = 91
    - Val (3 events, stride 12): 3 * ((49-24)//12 + 1) = 3 * 3 = 9
    - Test (10 events, stride 12): 10 * ((49-24)//12 + 1) = 10 * 3 = 30
    """
    ds_train = SEVIRDataset(H5_PATH, MANIFEST_DIR / "source_train.csv", stride=2)
    ds_val = SEVIRDataset(H5_PATH, MANIFEST_DIR / "source_val.csv", stride=12)
    ds_test = SEVIRDataset(H5_PATH, MANIFEST_DIR / "target_test.csv", stride=12)

    assert len(ds_train) == 91, f"Expected 91 train windows, got {len(ds_train)}"
    assert len(ds_val) == 9, f"Expected 9 val windows, got {len(ds_val)}"
    assert len(ds_test) == 30, f"Expected 30 test windows, got {len(ds_test)}"

    ds_train.close()
    ds_val.close()
    ds_test.close()


def test_dataloader_batch(ensure_manifests):
    """Iterate one batch and verify shapes include leading batch dimension."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    loader = create_dataloader(
        h5_path=H5_PATH,
        manifest_path=MANIFEST_DIR / "source_train.csv",
        config=cfg,
        split="train",
        batch_size=2,
    )

    batch = next(iter(loader))
    assert batch["input_vil"].shape == (2, 12, 1, 256, 256)
    assert batch["input_mask"].shape == (2, 12, 1, 256, 256)
    assert batch["target_vil"].shape == (2, 12, 1, 256, 256)
    assert batch["target_mask"].shape == (2, 12, 1, 256, 256)
    assert batch["target_pattern"].shape == (2, 12, 1, 256, 256)
    assert len(batch["event_id"]) == 2
    assert len(batch["start_frame"]) == 2


def test_no_data_leakage(ensure_manifests):
    """Verify event IDs from train/val/test datasets are strictly disjoint."""
    ds_train = SEVIRDataset(H5_PATH, MANIFEST_DIR / "source_train.csv", stride=2)
    ds_val = SEVIRDataset(H5_PATH, MANIFEST_DIR / "source_val.csv", stride=12)
    ds_test = SEVIRDataset(H5_PATH, MANIFEST_DIR / "target_test.csv", stride=12)

    train_events = {sample[0] for sample in ds_train.samples}
    val_events = {sample[0] for sample in ds_val.samples}
    test_events = {sample[0] for sample in ds_test.samples}

    assert train_events.isdisjoint(val_events), "Leakage detected between Train and Val!"
    assert train_events.isdisjoint(test_events), "Leakage detected between Train and Test!"
    assert val_events.isdisjoint(test_events), "Leakage detected between Val and Test!"

    ds_train.close()
    ds_val.close()
    ds_test.close()


if __name__ == "__main__":
    print("=" * 60)
    print("Running Step 1 Data Engine Smoke Tests...")
    print("=" * 60)

    # 1. Generate manifests
    manifests = build_manifests()
    print("[PASS] Manifests generated successfully.")

    # 2. Run unit tests
    test_manifests_no_overlap(manifests)
    print("[PASS] Test 1 Passed: test_manifests_no_overlap")

    test_manifests_correct_counts(manifests)
    print("[PASS] Test 2 Passed: test_manifests_correct_counts")

    test_validity_mask_sentinel()
    print("[PASS] Test 3 Passed: test_validity_mask_sentinel")

    test_normalization_range()
    print("[PASS] Test 4 Passed: test_normalization_range")

    test_pattern_mask_respects_validity()
    print("[PASS] Test 5 Passed: test_pattern_mask_respects_validity")

    test_resize_preserves_binary()
    print("[PASS] Test 6 Passed: test_resize_preserves_binary")

    test_dataset_shapes(manifests)
    print("[PASS] Test 7 Passed: test_dataset_shapes")

    test_dataset_length(manifests)
    print("[PASS] Test 8 Passed: test_dataset_length")

    test_dataloader_batch(manifests)
    print("[PASS] Test 9 Passed: test_dataloader_batch")

    test_no_data_leakage(manifests)
    print("[PASS] Test 10 Passed: test_no_data_leakage")

    print("\n" + "=" * 60)
    print("ALL 10 TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)
