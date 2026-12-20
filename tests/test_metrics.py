"""Unit and smoke tests for pixel-level and object-level verification metrics.

Verifies:
1. masked_mae and masked_rmse on identical arrays return 0.0.
2. masked_mae and masked_rmse on all-invalid arrays return 0.0.
3. csi, pod, far edge cases (perfect score, worst score, zero division).
4. Contingency table and metric accuracy on the specification's 3x3 hand-computed example.
5. compute_metrics_by_lead_time correctly computes rows and maps frames (2->15min, 5->30min, etc.).
6. extract_storm_objects returns empty list for blank mask and correctly extracts blobs with centroids and areas.
7. min_area threshold excludes sub-threshold noise components.
8. match_objects correctly identifies 1-to-1 matches, false alarms, misses, and respects max_distance.
9. compute_object_metrics returns object_csi=1.0 and zero centroid distance for identical masks.
10. compute_object_metrics_sequence produces expected DataFrame schema and values across lead times.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics.object_metrics import (
    compute_object_metrics,
    compute_object_metrics_sequence,
    extract_storm_objects,
    match_objects,
)
from src.metrics.pixel_metrics import (
    compute_metrics_by_lead_time,
    contingency_table,
    csi,
    far,
    masked_mae,
    masked_rmse,
    pod,
)


# ---------------------------------------------------------------------------
# Pixel-level Metric Tests
# ---------------------------------------------------------------------------


def test_mae_perfect():
    """masked_mae(x, x, mask) == 0.0"""
    arr = np.random.rand(12, 64, 64)
    mask = np.ones((12, 64, 64))
    assert masked_mae(arr, arr, mask) == 0.0


def test_rmse_perfect():
    """masked_rmse(x, x, mask) == 0.0"""
    arr = np.random.rand(12, 64, 64)
    mask = np.ones((12, 64, 64))
    assert masked_rmse(arr, arr, mask) == 0.0


def test_pixel_metrics_all_invalid():
    """All-invalid mask returns 0.0 without error."""
    arr1 = np.random.rand(10, 10)
    arr2 = np.random.rand(10, 10)
    mask = np.zeros((10, 10))

    assert masked_mae(arr1, arr2, mask) == 0.0
    assert masked_rmse(arr1, arr2, mask) == 0.0


def test_csi_perfect_and_worst():
    """Verify CSI boundary values."""
    assert csi(hits=10, misses=0, false_alarms=0) == 1.0
    assert csi(hits=0, misses=5, false_alarms=5) == 0.0
    assert csi(hits=0, misses=0, false_alarms=0) == 0.0  # Safe zero division


def test_pod_and_far_boundary():
    """Verify POD and FAR boundary values and safe divisions."""
    assert pod(hits=10, misses=0) == 1.0
    assert pod(hits=0, misses=5) == 0.0
    assert pod(hits=0, misses=0) == 0.0

    assert far(hits=10, false_alarms=0) == 0.0
    assert far(hits=0, false_alarms=5) == 1.0
    assert far(hits=0, false_alarms=0) == 0.0


def test_contingency_hand_computed():
    """Verify hits/misses/FA on the known 3x3 hand-computed example from the spec:

    target = [[1, 1, 0],     pred = [[1, 0, 0],     mask = [[1, 1, 1],
              [0, 0, 1],             [1, 0, 1],              [1, 1, 1],
              [0, 1, 0]]             [0, 0, 0]]              [1, 1, 1]]

    At threshold where target > 0 and pred > 0:
    hits = 2 (positions [0,0] and [1,2])
    misses = 2 (positions [0,1] and [2,1])
    false_alarms = 1 (position [1,0])
    correct_negatives = 4
    CSI = 2 / (2 + 2 + 1) = 0.4
    POD = 2 / (2 + 2) = 0.5
    FAR = 1 / (2 + 1) = 0.333333...
    """
    target = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    pred = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    mask = np.ones((3, 3))

    ct = contingency_table(pred, target, mask, threshold=0.5, scale=1.0)
    assert ct["hits"] == 2
    assert ct["misses"] == 2
    assert ct["false_alarms"] == 1
    assert ct["correct_negatives"] == 4

    assert pytest.approx(csi(ct["hits"], ct["misses"], ct["false_alarms"]), rel=1e-3) == 0.4
    assert pytest.approx(pod(ct["hits"], ct["misses"]), rel=1e-3) == 0.5
    assert pytest.approx(far(ct["hits"], ct["false_alarms"]), rel=1e-3) == 1.0 / 3.0


def test_lead_time_mapping():
    """Verify compute_metrics_by_lead_time maps frames 2, 5, 8, 11 to 15, 30, 45, 60 minutes."""
    t_steps = 12
    pred = np.zeros((t_steps, 16, 16))
    target = np.zeros((t_steps, 16, 16))
    mask = np.ones((t_steps, 16, 16))

    lead_times = [2, 5, 8, 11]
    thresholds = [16, 74]

    df = compute_metrics_by_lead_time(
        pred=pred,
        target=target,
        mask=mask,
        lead_times=lead_times,
        thresholds=thresholds,
    )

    assert len(df) == len(lead_times) * len(thresholds)
    expected_cols = [
        "lead_time_frame",
        "lead_time_min",
        "threshold",
        "mae",
        "rmse",
        "csi",
        "pod",
        "far",
    ]
    for col in expected_cols:
        assert col in df.columns

    mapping = dict(zip(df["lead_time_frame"], df["lead_time_min"]))
    assert mapping[2] == 15
    assert mapping[5] == 30
    assert mapping[8] == 45
    assert mapping[11] == 60


# ---------------------------------------------------------------------------
# Object-level Metric Tests
# ---------------------------------------------------------------------------


def test_object_extraction_empty():
    """Empty mask yields zero storm objects."""
    mask = np.zeros((64, 64))
    objects = extract_storm_objects(mask, min_area=5)
    assert len(objects) == 0


def test_object_extraction_known():
    """Mask with two distinct blobs yields two objects with correct centroids and areas."""
    mask = np.zeros((20, 20))
    # Blob 1: 3x3 square at top-left [1..3, 1..3] -> area 9, centroid (2.0, 2.0)
    mask[1:4, 1:4] = 1.0
    # Blob 2: 4x4 square at [10..13, 10..13] -> area 16, centroid (11.5, 11.5)
    mask[10:14, 10:14] = 1.0

    objects = extract_storm_objects(mask, min_area=5)
    assert len(objects) == 2

    # Sort objects by area
    objects.sort(key=lambda o: o["area"])
    o1, o2 = objects[0], objects[1]

    assert o1["area"] == 9
    assert pytest.approx(o1["centroid_y"], abs=1e-2) == 2.0
    assert pytest.approx(o1["centroid_x"], abs=1e-2) == 2.0
    assert o1["bbox"] == (1, 1, 3, 3)

    assert o2["area"] == 16
    assert pytest.approx(o2["centroid_y"], abs=1e-2) == 11.5
    assert pytest.approx(o2["centroid_x"], abs=1e-2) == 11.5
    assert o2["bbox"] == (10, 10, 13, 13)


def test_object_extraction_min_area_filter():
    """Objects smaller than min_area are excluded."""
    mask = np.zeros((20, 20))
    # 2x2 square -> area 4
    mask[1:3, 1:3] = 1.0
    # 4x4 square -> area 16
    mask[10:14, 10:14] = 1.0

    objects = extract_storm_objects(mask, min_area=10)
    assert len(objects) == 1
    assert objects[0]["area"] == 16


def test_object_matching_identical():
    """Identical masks produce all matched objects with 0 distance and CSI=1.0."""
    mask = np.zeros((30, 30))
    mask[2:6, 2:6] = 1.0
    mask[15:20, 15:20] = 1.0

    metrics = compute_object_metrics(mask, mask, min_area=5, max_distance=20.0)
    assert metrics["count_pred"] == 2.0
    assert metrics["count_target"] == 2.0
    assert metrics["num_matches"] == 2.0
    assert metrics["num_false_alarms"] == 0.0
    assert metrics["num_misses"] == 0.0
    assert metrics["mean_centroid_distance"] == 0.0
    assert metrics["mean_area_error"] == 0.0
    assert metrics["object_csi"] == 1.0


def test_object_matching_distance_cutoff():
    """Objects farther than max_distance are not matched (counted as FA and Miss)."""
    obj_pred = [{"centroid_y": 0.0, "centroid_x": 0.0, "area": 20}]
    obj_target = [{"centroid_y": 100.0, "centroid_x": 100.0, "area": 20}]

    matches, unmatched_pred, unmatched_target = match_objects(
        obj_pred, obj_target, max_distance=50.0
    )
    assert len(matches) == 0
    assert unmatched_pred == [0]
    assert unmatched_target == [0]


def test_compute_object_metrics_sequence():
    """Verify compute_object_metrics_sequence outputs DataFrame with correct lead times."""
    t_steps = 12
    pred_seq = np.zeros((t_steps, 32, 32))
    target_seq = np.zeros((t_steps, 32, 32))

    # Add a storm blob at frame 2
    pred_seq[2, 5:10, 5:10] = 1.0
    target_seq[2, 5:10, 5:10] = 1.0

    df = compute_object_metrics_sequence(
        pred_masks=pred_seq,
        target_masks=target_seq,
        lead_times=[2, 5],
        min_area=5,
    )

    assert len(df) == 2
    assert "object_csi" in df.columns
    assert "mean_centroid_distance" in df.columns
    # Frame 2 has matching blob
    row_frame2 = df[df["lead_time_frame"] == 2].iloc[0]
    assert row_frame2["object_csi"] == 1.0
    assert row_frame2["num_matches"] == 1.0
