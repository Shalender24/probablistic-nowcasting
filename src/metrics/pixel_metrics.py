"""Pixel-level meteorological verification metrics for precipitation nowcasting.

Operates on NumPy arrays detached from computation graphs. Computes MAE, RMSE,
and contingency table metrics (CSI, POD, FAR) strictly over valid pixels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_arrays(
    pred: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> None:
    """Validate that array shapes match."""
    if pred.shape != target.shape or pred.shape != mask.shape:
        raise ValueError(
            f"Shape mismatch: pred {pred.shape}, target {target.shape}, "
            f"and mask {mask.shape} must match."
        )


def masked_mae(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Compute Mean Absolute Error over valid pixels.

    Args:
        pred: Predicted VIL array [0, 1].
        target: Ground truth VIL array [0, 1].
        mask: Binary validity mask (1 = valid, 0 = invalid).

    Returns:
        MAE over valid pixels as float, or 0.0 if no valid pixels exist.
    """
    _validate_arrays(pred, target, mask)
    valid = mask > 0.5
    valid_count = np.count_nonzero(valid)
    if valid_count == 0:
        return 0.0
    return float(np.sum(np.abs(pred[valid] - target[valid])) / valid_count)


def masked_rmse(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Compute Root Mean Squared Error over valid pixels.

    Args:
        pred: Predicted VIL array [0, 1].
        target: Ground truth VIL array [0, 1].
        mask: Binary validity mask (1 = valid, 0 = invalid).

    Returns:
        RMSE over valid pixels as float, or 0.0 if no valid pixels exist.
    """
    _validate_arrays(pred, target, mask)
    valid = mask > 0.5
    valid_count = np.count_nonzero(valid)
    if valid_count == 0:
        return 0.0
    sq_err = (pred[valid] - target[valid]) ** 2
    return float(np.sqrt(np.sum(sq_err) / valid_count))


def contingency_table(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    threshold: float,
    scale: float = 254.0,
) -> dict[str, int]:
    """Compute contingency table counts at a given raw VIL threshold.

    The threshold is normalized by dividing by scale (e.g., threshold / 254.0).
    Only valid pixels (mask > 0.5) are included in the evaluation.

    Args:
        pred: Predicted VIL array [0, 1].
        target: Ground truth VIL array [0, 1].
        mask: Binary validity mask.
        threshold: Raw VIL threshold (e.g., 16, 74, 133, 160).
        scale: Normalization scale factor for VIL (default 254.0).

    Returns:
        Dictionary with keys 'hits', 'misses', 'false_alarms', 'correct_negatives'.
    """
    _validate_arrays(pred, target, mask)
    norm_thresh = float(threshold) / float(scale)
    valid = mask > 0.5

    pred_pos = (pred >= norm_thresh) & valid
    target_pos = (target >= norm_thresh) & valid

    hits = int(np.count_nonzero(pred_pos & target_pos))
    misses = int(np.count_nonzero((~pred_pos) & target_pos & valid))
    false_alarms = int(np.count_nonzero(pred_pos & (~target_pos) & valid))
    correct_negatives = int(np.count_nonzero((~pred_pos) & (~target_pos) & valid))

    return {
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "correct_negatives": correct_negatives,
    }


def csi(hits: int, misses: int, false_alarms: int) -> float:
    """Critical Success Index (Threat Score).

    CSI = hits / (hits + misses + false_alarms).
    Returns 0.0 if denominator is zero.
    """
    denom = hits + misses + false_alarms
    if denom == 0:
        return 0.0
    return float(hits / denom)


def pod(hits: int, misses: int) -> float:
    """Probability of Detection (Hit Rate).

    POD = hits / (hits + misses).
    Returns 0.0 if denominator is zero.
    """
    denom = hits + misses
    if denom == 0:
        return 0.0
    return float(hits / denom)


def far(hits: int, false_alarms: int) -> float:
    """False Alarm Ratio.

    FAR = false_alarms / (hits + false_alarms).
    Returns 0.0 if denominator is zero.
    """
    denom = hits + false_alarms
    if denom == 0:
        return 0.0
    return float(false_alarms / denom)


def compute_metrics_by_lead_time(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    lead_times: list[int],
    thresholds: list[int | float],
    scale: float = 254.0,
    frame_interval_minutes: int = 5,
) -> pd.DataFrame:
    """Compute MAE, RMSE, CSI, POD, FAR at specified lead times and thresholds.

    Args:
        pred: (T, H, W) or (T, 1, H, W) predicted sequence.
        target: (T, H, W) or (T, 1, H, W) ground truth sequence.
        mask: (T, H, W) or (T, 1, H, W) validity mask sequence.
        lead_times: Frame indices within the forecast sequence (e.g., [2, 5, 8, 11]).
        thresholds: List of raw VIL thresholds (e.g., [16, 74, 133, 160]).
        scale: Normalization scale factor for VIL (default 254.0).
        frame_interval_minutes: Minutes between consecutive forecast frames (default 5).
            Issue 14 fix: previously this was hardcoded as 5 inside the function, making
            the lead_time_min column silently wrong if the dataset uses a different
            temporal resolution. Callers can now pass the correct interval explicitly.

    Returns:
        DataFrame with columns:
            lead_time_frame, lead_time_min, threshold, mae, rmse, csi, pod, far
    """
    _validate_arrays(pred, target, mask)

    # Standardize shapes to (T, H, W)
    if pred.ndim == 4 and pred.shape[1] == 1:
        p = pred[:, 0, :, :]
        t = target[:, 0, :, :]
        m = mask[:, 0, :, :]
    elif pred.ndim == 3:
        p = pred
        t = target
        m = mask
    else:
        p = pred
        t = target
        m = mask

    records = []
    for frame_idx in lead_times:
        # Issue 14 fix: use the configurable frame_interval_minutes instead of
        # the previously hardcoded literal 5.
        lead_time_min = (frame_idx + 1) * frame_interval_minutes
        pred_f = p[frame_idx]
        target_f = t[frame_idx]
        mask_f = m[frame_idx]

        f_mae = masked_mae(pred_f, target_f, mask_f)
        f_rmse = masked_rmse(pred_f, target_f, mask_f)

        for thresh in thresholds:
            ct = contingency_table(pred_f, target_f, mask_f, threshold=thresh, scale=scale)
            score_csi = csi(ct["hits"], ct["misses"], ct["false_alarms"])
            score_pod = pod(ct["hits"], ct["misses"])
            score_far = far(ct["hits"], ct["false_alarms"])

            records.append(
                {
                    "lead_time_frame": int(frame_idx),
                    "lead_time_min": int(lead_time_min),
                    "threshold": float(thresh),
                    "mae": float(f_mae),
                    "rmse": float(f_rmse),
                    "csi": float(score_csi),
                    "pod": float(score_pod),
                    "far": float(score_far),
                }
            )

    return pd.DataFrame(records)
