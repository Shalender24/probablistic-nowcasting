"""Smoke Test for Earthformer Package.

Verifies:
  1. Cuboid attention forward pass.
  2. EarthformerProbabilistic forward and backward passes.
  3. Multi-objective loss & KL annealing calculation.
  4. Real dataset sequence loading from vil_fast_256.h5.
"""

import sys
import torch
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from earthformer.cuboid_attention import SpaceTimeTransformerBlock
from earthformer.model import EarthformerProbabilistic
from earthformer.loss import EarthformerCVAELoss
from earthformer.dataset import EarthformerSEVIRDataset


def test_cuboid_block():
    print("[1/4] Testing SpaceTimeTransformerBlock...")
    block = SpaceTimeTransformerBlock(dim=32, num_heads=4, cuboid_size=(2, 4, 4))
    x = torch.randn(2, 6, 32, 32, 32)  # (B, T, H, W, C)
    out = block(x)
    assert out.shape == x.shape, f"Shape mismatch: {out.shape} vs {x.shape}"
    print("      --> Passed! Shape:", out.shape)


def test_model_forward_backward():
    print("[2/4] Testing EarthformerProbabilistic forward & backward...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"      Using device: {device}")

    # Use smaller base_dim for quick test
    model = EarthformerProbabilistic(
        in_frames=12,
        forecast_frames=12,
        in_channels=1,
        base_dim=32,
        latent_dim=16,
        cuboid_size=(2, 4, 4),
        enc_depth=2,
        dec_depth=2,
    ).to(device)

    # Test resolution 128x128 for quick smoke test
    x = torch.randn(2, 12, 1, 128, 128, device=device)
    y = torch.randn(2, 12, 1, 128, 128, device=device)

    # Forward
    out = model(x, target_gt=y, sample_noise=True)
    assert out["forecast"].shape == (2, 12, 1, 128, 128)
    assert out["pattern_mask"].shape == (2, 12, 1, 128, 128)
    print("      --> Forward passed! Output shape:", out["forecast"].shape)

    # Loss & Backward
    criterion = EarthformerCVAELoss(lambda_pattern=0.5, beta_kl_target=0.001)
    mask = torch.ones_like(y)
    pattern = (y > 0.5).float()
    losses = criterion(out, y, pattern, mask, current_epoch=5)
    loss = losses["total_loss"]
    loss.backward()
    print(f"      --> Backward passed! Total Loss: {loss.item():.4f}")


def test_loss_kl_annealing():
    print("[3/4] Testing KL annealing schedule...")
    criterion = EarthformerCVAELoss(beta_kl_target=0.01, kl_warmup_epochs=10)
    w0 = criterion.get_kl_weight(0)
    w5 = criterion.get_kl_weight(5)
    w10 = criterion.get_kl_weight(10)
    w15 = criterion.get_kl_weight(15)
    assert w0 == 0.0
    assert abs(w5 - 0.005) < 1e-6
    assert abs(w10 - 0.01) < 1e-6
    assert abs(w15 - 0.01) < 1e-6
    print(f"      --> Annealing verified: Epoch 0: {w0}, Epoch 5: {w5}, Epoch 10: {w10}")


def test_dataset_loading():
    print("[4/4] Testing Dataset loader with real HDF5 file...")
    h5_path = "data/processed/vil_fast_256.h5"
    manifest_path = "manifests/source_train.csv"

    if Path(h5_path).exists() and Path(manifest_path).exists():
        dataset = EarthformerSEVIRDataset(h5_path=h5_path, manifest_path=manifest_path, stride=6)
        print(f"      Loaded dataset: {len(dataset)} sliding window samples.")
        sample = dataset[0]
        assert sample["input_vil"].shape == (12, 1, 256, 256)
        assert sample["target_vil"].shape == (12, 1, 256, 256)
        print("      --> Dataset sample verified: input shape", sample["input_vil"].shape)
    else:
        print("      --> Skipped (dataset file not found locally)")


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING PROBABILISTIC EARTHFORMER SMOKE TEST")
    print("=" * 60)
    test_cuboid_block()
    test_model_forward_backward()
    test_loss_kl_annealing()
    test_dataset_loading()
    print("=" * 60)
    print("ALL TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)
