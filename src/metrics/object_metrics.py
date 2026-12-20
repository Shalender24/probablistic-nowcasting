"""Object-level (storm cell) verification metrics using connected component analysis.

Extracts discrete storm cells, matches predicted cells to observed cells using
greedy nearest-neighbor matching on centroids, and computes object-level CSI,
displacement errors, and area errors.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import scipy.ndimage


def extract_storm_objects(
    binary_mask: np.ndarray,
    min_area: int = 10,
) -> list[dict[str, Any]]:
    """Extract storm cell objects from a binary mask using connected components.

    Args:
        binary_mask: 2D binary storm mask of shape (H, W) or (1, H, W).
        min_area: Minimum connected component area in pixels (default 10).

    Returns:
        List of dicts, each containing:
            - 'label_id': int
            - 'area': int (pixel count)
            - 'centroid_y': float
            - 'centroid_x': float
            - 'bbox': (min_row, min_col, max_row, max_col)
    """
    mask_2d = np.squeeze(binary_mask)
    if mask_2d.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {binary_mask.shape}")

    bin_arr = (mask_2d > 0.5).astype(np.uint8)
    labeled_array, num_features = scipy.ndimage.label(bin_arr)

    if num_features == 0:
        return []

    objects = []
    # Compute areas and centroids
    for label_id in range(1, num_features + 1):
        coords = np.argwhere(labeled_array == label_id)
        area = int(len(coords))
        if area < min_area:
            continue

        cy, cx = scipy.ndimage.center_of_mass(bin_arr, labeled_array, label_id)
        min_row, min_col = coords.min(axis=0)
        max_row, max_col = coords.max(axis=0)

        objects.append(
            {
                "label_id": int(label_id),
                "area": area,
                "centroid_y": float(cy),
                "centroid_x": float(cx),
                "bbox": (int(min_row), int(min_col), int(max_row), int(max_col)),
            }
        )

    return objects


def match_objects(
    objects_pred: list[dict[str, Any]],
    objects_target: list[dict[str, Any]],
    max_distance: float = 50.0,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match predicted storm objects to target storm objects using centroid distance.

    Uses greedy nearest-neighbor matching.

    Args:
        objects_pred: List of predicted storm objects.
        objects_target: List of ground-truth target storm objects.
        max_distance: Maximum centroid Euclidean distance (in pixels) for a valid match.

    Returns:
        matches: list of (pred_idx, target_idx) pairs.
        unmatched_pred: list of unmatched pred indices (false alarms).
        unmatched_target: list of unmatched target indices (misses).
    """
    num_pred = len(objects_pred)
    num_target = len(objects_target)

    if num_pred == 0:
        return [], [], list(range(num_target))
    if num_target == 0:
        return [], list(range(num_pred)), []

    # 1. Compute pairwise centroid distances
    candidate_pairs = []
    for i, p in enumerate(objects_pred):
        for j, t in enumerate(objects_target):
            dist = math.hypot(
                p["centroid_y"] - t["centroid_y"],
                p["centroid_x"] - t["centroid_x"],
            )
            if dist <= max_distance:
                candidate_pairs.append((dist, i, j))

    # 2. Sort candidate pairs ascending by distance
    candidate_pairs.sort(key=lambda x: x[0])

    # 3. Greedy assignment
    matched_pred = set()
    matched_target = set()
    matches = []

    for dist, i, j in candidate_pairs:
        if i not in matched_pred and j not in matched_target:
            matched_pred.add(i)
            matched_target.add(j)
            matches.append((i, j))

    unmatched_pred = [i for i in range(num_pred) if i not in matched_pred]
    unmatched_target = [j for j in range(num_target) if j not in matched_target]

    return matches, unmatched_pred, unmatched_target


def compute_object_metrics(
    pred_mask: np.ndarray,
    target_mask: np.ndarray,
    min_area: int = 10,
    max_distance: float = 50.0,
) -> dict[str, float]:
    """Compute object-level verification metrics for a single frame.

    Args:
        pred_mask: Binary predicted storm mask of shape (H, W).
        target_mask: Binary ground truth storm mask of shape (H, W).
        min_area: Minimum component area in pixels.
        max_distance: Maximum matching centroid distance in pixels.

    Returns:
        Dict with metrics:
            - count_pred: number of predicted storm objects
            - count_target: number of observed storm objects
            - count_error: count_pred - count_target
            - num_matches: number of matched object pairs
            - num_false_alarms: unmatched predicted objects
            - num_misses: unmatched target objects
            - mean_centroid_distance: mean centroid distance of matched pairs (pixels)
            - mean_area_error: mean |pred_area - target_area| for matched pairs
            - object_csi: matches / (matches + false_alarms + misses)
    """
    objects_pred = extract_storm_objects(pred_mask, min_area=min_area)
    objects_target = extract_storm_objects(target_mask, min_area=min_area)

    matches, unmatched_pred, unmatched_target = match_objects(
        objects_pred, objects_target, max_distance=max_distance
    )

    count_pred = len(objects_pred)
    count_target = len(objects_target)
    count_error = count_pred - count_target
    num_matches = len(matches)
    num_false_alarms = len(unmatched_pred)
    num_misses = len(unmatched_target)

    if num_matches > 0:
        distances = [
            math.hypot(
                objects_pred[p]["centroid_y"] - objects_target[t]["centroid_y"],
                objects_pred[p]["centroid_x"] - objects_target[t]["centroid_x"],
            )
            for p, t in matches
        ]
        mean_centroid_distance = float(np.mean(distances))

        area_errors = [
            abs(objects_pred[p]["area"] - objects_target[t]["area"])
            for p, t in matches
        ]
        mean_area_error = float(np.mean(area_errors))
    else:
        mean_centroid_distance = 0.0
        mean_area_error = 0.0

    denom = num_matches + num_false_alarms + num_misses
    if denom == 0:
        # Both masks have zero objects -> perfect agreement
        object_csi = 1.0
    else:
        object_csi = float(num_matches / denom)

    return {
        "count_pred": float(count_pred),
        "count_target": float(count_target),
        "count_error": float(count_error),
        "num_matches": float(num_matches),
        "num_false_alarms": float(num_false_alarms),
        "num_misses": float(num_misses),
        "mean_centroid_distance": float(mean_centroid_distance),
        "mean_area_error": float(mean_area_error),
        "object_csi": float(object_csi),
    }


def compute_object_metrics_sequence(
    pred_masks: np.ndarray,
    target_masks: np.ndarray,
    lead_times: list[int],
    min_area: int = 10,
    max_distance: float = 50.0,
) -> pd.DataFrame:
    """Compute object metrics across lead times for a sequence.

    Args:
        pred_masks: (T, H, W) or (T, 1, H, W) sequence of predicted binary masks.
        target_masks: (T, H, W) or (T, 1, H, W) sequence of target binary masks.
        lead_times: Frame indices within the forecast sequence (e.g., [2, 5, 8, 11]).
        min_area: Minimum component area in pixels.
        max_distance: Maximum centroid distance for matching.

    Returns:
        DataFrame with columns:
            lead_time_frame, lead_time_min, count_pred, count_target, count_error,
            num_matches, num_false_alarms, num_misses,
            mean_centroid_distance, mean_area_error, object_csi
    """
    if pred_masks.ndim == 4 and pred_masks.shape[1] == 1:
        p_seq = pred_masks[:, 0, :, :]
        t_seq = target_masks[:, 0, :, :]
    else:
        p_seq = pred_masks
        t_seq = target_masks

    records = []
    for frame_idx in lead_times:
        lead_time_min = (frame_idx + 1) * 5
        metrics = compute_object_metrics(
            p_seq[frame_idx],
            t_seq[frame_idx],
            min_area=min_area,
            max_distance=max_distance,
        )
        record = {
            "lead_time_frame": int(frame_idx),
            "lead_time_min": int(lead_time_min),
            **metrics,
        }
        records.append(record)

    return pd.DataFrame(records)
