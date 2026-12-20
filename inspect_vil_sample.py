
import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

path = Path("data/processed/vil_test_sample.h5")

with h5py.File(path, "r") as f:
    ids = f["id"][:]
    vil = f["vil"]

    event_index = 0
    event_id = ids[event_index].decode("utf-8").strip()

    # Read just this event.
    event = vil[event_index]

    print("Event ID:", event_id)
    print("Event shape (height, width, frames):", event.shape)
    print("Data type:", event.dtype)
    print("Min / max:", int(event.min()), int(event.max()))

    # Check whether frames differ over time.
    frame_means = event.mean(axis=(0, 1))
    print("Mean value of first 10 frames:")
    print(np.round(frame_means[:10], 2))

    # Display selected frames from the sequence.
    frame_indices = [0, 10, 20, 30, 40, 48]

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for ax, frame_index in zip(axes.flat, frame_indices):
        ax.imshow(event[:, :, frame_index], cmap="turbo", vmin=0, vmax=255)
        ax.set_title(f"Frame {frame_index}")
        ax.axis("off")

    fig.suptitle(f"SEVIR VIL sequence: {event_id}")
    plt.tight_layout()
    plt.savefig("data/processed/vil_sample_frames.png", dpi=150)
    plt.show()
