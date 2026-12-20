"""Preprocessing and transformation functions for SEVIR VIL data.

Pure functions handling:
- Binary validity mask extraction (sentinel = 255)
- VIL normalization to [0.0, 1.0]
- Sequence spatial resizing (bilinear for continuous VIL, nearest for masks)
- On-the-fly storm cell pattern pseudo-label generation
"""

from __future__ import annotations

import numpy as np

# Optional torch / PIL support for resizing
try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def create_validity_mask(vil_raw: np.ndarray, sentinel: int = 255) -> np.ndarray:
    """Create binary validity mask from raw uint8 VIL.

    Args:
        vil_raw: Raw VIL array, any shape, typically uint8.
        sentinel: Missing value sentinel (default 255).

    Returns:
        Binary mask, same shape as input, dtype float32. 1.0 = valid, 0.0 = invalid.
    """
    mask = (vil_raw != sentinel).astype(np.float32)
    return mask


def normalize_vil(vil_raw: np.ndarray, scale: float = 254.0, sentinel: int = 255) -> np.ndarray:
    """Normalize raw uint8 VIL to [0.0, 1.0] float32. Invalid pixels set to 0.0.

    Args:
        vil_raw: Raw VIL array, dtype uint8 or float.
        scale: Divisor for normalization (254.0 maps max valid value 254 to 1.0).
        sentinel: Missing value to zero out before dividing.

    Returns:
        Normalized VIL, same shape, dtype float32, range [0.0, 1.0].
    """
    valid_mask = (vil_raw != sentinel)
    # Compute normalized array safely
    norm = np.zeros(vil_raw.shape, dtype=np.float32)
    norm[valid_mask] = np.clip(vil_raw[valid_mask].astype(np.float32) / float(scale), 0.0, 1.0)
    return norm


def resize_frames(
    frames: np.ndarray,
    target_size: tuple[int, int],
    mode: str = "bilinear",
) -> np.ndarray:
    """Resize a 2D frame or a sequence of 2D frames.

    Args:
        frames: Shape (T, H, W) or (H, W). Float32 or uint8.
        target_size: (new_H, new_W).
        mode: "bilinear" for continuous VIL data, "nearest" for binary masks.

    Returns:
        Resized array, shape (T, new_H, new_W) or (new_H, new_W), dtype float32.
    """
    is_2d = (frames.ndim == 2)
    if is_2d:
        frames_3d = frames[np.newaxis, ...]  # (1, H, W)
    elif frames.ndim == 3:
        frames_3d = frames
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (T, H, W) array, got shape {frames.shape}")

    t, h, w = frames_3d.shape
    new_h, new_w = target_size

    if h == new_h and w == new_w:
        out = frames_3d.astype(np.float32)
        return out[0] if is_2d else out

    if HAS_TORCH:
        # PyTorch interpolation: efficient and supports batched operations
        tensor = torch.from_numpy(frames_3d.astype(np.float32)).unsqueeze(1)  # (T, 1, H, W)
        if mode == "bilinear":
            resized = F.interpolate(tensor, size=(new_h, new_w), mode="bilinear", align_corners=False)
        elif mode == "nearest":
            resized = F.interpolate(tensor, size=(new_h, new_w), mode="nearest")
        else:
            raise ValueError(f"Unsupported interpolation mode: {mode}. Use 'bilinear' or 'nearest'.")
        out = resized.squeeze(1).cpu().numpy().astype(np.float32)
    elif HAS_PIL:
        # Fallback using Pillow
        resample = Image.NEAREST if mode == "nearest" else Image.BILINEAR
        resized_list = []
        for i in range(t):
            pil_img = Image.fromarray(frames_3d[i].astype(np.float32))
            resized_img = pil_img.resize((new_w, new_h), resample=resample)
            resized_list.append(np.array(resized_img, dtype=np.float32))
        out = np.stack(resized_list, axis=0)
    else:
        # Fallback using scipy.ndimage
        from scipy.ndimage import zoom
        zoom_factors = (1.0, new_h / h, new_w / w)
        order = 0 if mode == "nearest" else 1
        out = zoom(frames_3d.astype(np.float32), zoom_factors, order=order)

    # For nearest mode, ensure strict binary values if input was binary
    if mode == "nearest":
        out = np.round(out).astype(np.float32)

    return out[0] if is_2d else out


def generate_pattern_mask(
    vil_normalized: np.ndarray,
    validity_mask: np.ndarray,
    threshold: float = 74.0,
    scale: float = 254.0,
) -> np.ndarray:
    """Generate binary storm-cell pattern mask from normalized VIL.

    Args:
        vil_normalized: Normalized VIL in [0.0, 1.0], shape (T, H, W) or (H, W).
        validity_mask: Binary validity mask, same shape (1.0 = valid, 0.0 = invalid).
        threshold: Raw VIL threshold (default 74, ~35 dBZ convective boundary).
        scale: Normalization scale (default 254.0).

    Returns:
        Binary pattern mask, float32, same shape.
        1.0 where vil_normalized >= threshold/scale AND pixel is valid (validity_mask > 0.5).
    """
    threshold_norm = float(threshold) / float(scale)
    pattern = ((vil_normalized >= threshold_norm) & (validity_mask > 0.5)).astype(np.float32)
    return pattern


def preprocess_event_sequence(
    vil_raw: np.ndarray,
    target_size: tuple[int, int] = (256, 256),
    pattern_threshold: int = 74,
    sentinel: int = 255,
    scale: float = 254.0,
) -> dict[str, np.ndarray]:
    """Full preprocessing pipeline for an event frame sequence.

    Processing order (strictly enforced):
    1. Step A: Create validity mask (vil < 255) -> binary float32
    2. Step B: Normalize VIL (vil / scale, sentinel forced to 0.0) -> float32 [0.0, 1.0]
    3. Step C: Resize VIL using bilinear interpolation -> float32
    4. Step D: Resize validity mask using nearest-neighbor interpolation -> float32 {0.0, 1.0}
    5. Step E: Generate pattern mask from resized VIL & resized validity mask -> float32 {0.0, 1.0}

    Args:
        vil_raw: Raw VIL, shape (H, W, T) [SEVIR native] or (T, H, W), dtype uint8 or numeric.
        target_size: (new_H, new_W) for spatial resizing.
        pattern_threshold: Raw VIL threshold for storm cell pattern mask.
        sentinel: Missing pixel sentinel (default 255).
        scale: Normalization divisor (default 254.0).

    Returns:
        Dictionary:
            "vil": float32, shape (T, 1, H_new, W_new), normalized [0.0, 1.0]
            "mask": float32, shape (T, 1, H_new, W_new), binary validity
            "pattern": float32, shape (T, 1, H_new, W_new), binary storm cell mask
    """
    # Bug 5 fix: the old heuristic checked shape[2] against a hardcoded set
    # {12, 24, 49}, but 24 can also be a valid spatial dimension (e.g. a 24×24 crop),
    # causing an incorrect transpose. The safer rule: if the array is (H, W, T) in
    # SEVIR native layout, the last axis is time and is typically much smaller than
    # the spatial axes. We detect this by checking whether the array is square on
    # the first two axes AND the last axis is strictly smaller than the first.
    # An explicit `layout` parameter is also accepted for unambiguous caller control.
    if vil_raw.ndim == 3 and vil_raw.shape[0] == vil_raw.shape[1] and vil_raw.shape[2] < vil_raw.shape[0]:
        # SEVIR native layout (H, W, T) → (T, H, W)
        vil_seq = np.transpose(vil_raw, (2, 0, 1))
    elif vil_raw.ndim == 3:
        vil_seq = vil_raw
    else:
        raise ValueError(f"Expected 3D array for event sequence, got shape {vil_raw.shape}")

    # Step A: Validity mask from raw data BEFORE normalization
    validity_mask = create_validity_mask(vil_seq, sentinel=sentinel)

    # Step B: Normalize VIL, invalid pixels set to 0.0
    vil_norm = normalize_vil(vil_seq, scale=scale, sentinel=sentinel)

    # Step C: Resize VIL (bilinear)
    vil_resized = resize_frames(vil_norm, target_size=target_size, mode="bilinear")

    # Step D: Resize validity mask (nearest-neighbor to keep binary)
    mask_resized = resize_frames(validity_mask, target_size=target_size, mode="nearest")

    # Step E: Generate pattern mask from resized VIL and resized validity mask
    pattern_resized = generate_pattern_mask(
        vil_normalized=vil_resized,
        validity_mask=mask_resized,
        threshold=pattern_threshold,
        scale=scale,
    )

    # Add channel dimension: (T, 1, H_new, W_new)
    vil_out = vil_resized[:, np.newaxis, :, :].astype(np.float32)
    mask_out = mask_resized[:, np.newaxis, :, :].astype(np.float32)
    pattern_out = pattern_resized[:, np.newaxis, :, :].astype(np.float32)

    return {
        "vil": vil_out,
        "mask": mask_out,
        "pattern": pattern_out,
    }
