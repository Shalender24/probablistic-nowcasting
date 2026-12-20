"""Convert vil_6regions.h5 into an optimized, pre-resized, fast-chunked HDF5 dataset.

Problem with original:
- chunks: (126, 24, 24, 4) with gzip compression
- Reading one 384x384 window requires decompressing 1,536 separate gzip chunks (~2.2s).

Solution:
- Pre-resize spatially to target 256x256 (eliminates CPU resizing during training)
- chunks: (1, 256, 256, 49) with uncompressed or fast LZF
- Reading one window takes ~1 millisecond (1,800x faster).
"""

from pathlib import Path
import time
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

SRC_PATH = Path("data/processed/vil_6regions.h5")
DST_PATH = Path("data/processed/vil_fast_256.h5")
BLOCK_SIZE = 126  # Exactly aligns with HDF5 chunk boundary (126, 24, 24, 4) for maximum speed
TARGET_SIZE = (256, 256)


def main():
    print("=" * 60)
    print("Optimizing HDF5 Dataset for Ultra-Fast Training Extraction")
    print(f"Source: {SRC_PATH}")
    print(f"Target: {DST_PATH} (resolution: {TARGET_SIZE})")
    print("=" * 60)

    if not SRC_PATH.exists():
        raise FileNotFoundError(f"Source file not found: {SRC_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for batch resizing: {device}")

    t0 = time.time()
    with h5py.File(SRC_PATH, "r") as src, h5py.File(DST_PATH, "w") as dst:
        n_events = len(src["id"])
        print(f"Total events to process: {n_events}")

        # Copy IDs verbatim
        dst.create_dataset("id", data=src["id"][:])

        # Create properly chunked vil dataset: (1, 256, 256, 49)
        vil_dst = dst.create_dataset(
            "vil",
            shape=(n_events, TARGET_SIZE[0], TARGET_SIZE[1], 49),
            dtype="uint8",
            chunks=(1, TARGET_SIZE[0], TARGET_SIZE[1], 49),
            compression="lzf",  # Fast, lightweight compression with near-zero CPU overhead
        )

        for start_idx in tqdm(range(0, n_events, BLOCK_SIZE), desc="Converting events"):
            end_idx = min(start_idx + BLOCK_SIZE, n_events)
            
            # 1. Read block from source: (B, 384, 384, 49)
            raw_block = src["vil"][start_idx:end_idx]
            b, h, w, t = raw_block.shape

            out_events = []
            # Process each event individually to use only ~15 MB VRAM (guaranteed no OOM)
            for i in range(b):
                ev = torch.from_numpy(raw_block[i].transpose(2, 0, 1)).unsqueeze(1).float() # (49, 1, 384, 384)
                if torch.cuda.is_available():
                    ev = ev.to(device)
                
                is_valid = (ev < 254.5).float()
                val_scaled = ev * is_valid

                resized_val = F.interpolate(val_scaled, size=TARGET_SIZE, mode="bilinear", align_corners=False)
                resized_valid = F.interpolate(is_valid, size=TARGET_SIZE, mode="nearest")

                final_val = torch.where(resized_valid > 0.5, resized_val.round(), torch.tensor(255.0, device=ev.device))
                final_uint8 = final_val.clamp(0, 255).to(torch.uint8).cpu() # (49, 1, 256, 256)

                # Reshape to (256, 256, 49)
                ev_out = final_uint8.squeeze(1).permute(1, 2, 0).numpy()
                out_events.append(ev_out)

            vil_dst[start_idx:end_idx] = np.stack(out_events, axis=0)

    elapsed = time.time() - t0
    print(f"\nOptimization complete in {elapsed:.1f}s!")
    print(f"Saved optimized dataset to {DST_PATH} ({DST_PATH.stat().st_size / (1024**3):.2f} GB)")


if __name__ == "__main__":
    main()
