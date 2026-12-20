"""Hierarchical Space-Time Earthformer with Latent CVAE and Multi-Task Pattern Heads.

Combines:
  1. Space-Time Cuboid Transformer Encoder-Decoder.
  2. Latent Conditional Variational Autoencoder (CVAE) for probabilistic ensemble forecasting.
  3. Multi-Task Convective Storm Core Pattern Head (>= 35 dBZ / VIL >= 74).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from earthformer.cuboid_attention import SpaceTimeTransformerBlock


class GaussianLatentCVAE(nn.Module):
    """Spatial-Temporal CVAE Bottleneck module with reparameterization trick."""

    def __init__(self, in_dim: int = 128, latent_dim: int = 32) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim

        # Prior network p(z | X)
        self.prior_conv = nn.Sequential(
            nn.Conv2d(in_dim, in_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.prior_mu = nn.Conv2d(in_dim, latent_dim, kernel_size=1)
        self.prior_logvar = nn.Conv2d(in_dim, latent_dim, kernel_size=1)

        # Posterior network q(z | X, Y) (training only)
        self.post_conv = nn.Sequential(
            nn.Conv2d(in_dim * 2, in_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.post_mu = nn.Conv2d(in_dim, latent_dim, kernel_size=1)
        self.post_logvar = nn.Conv2d(in_dim, latent_dim, kernel_size=1)

        # Projection back to feature space
        self.proj_back = nn.Conv2d(latent_dim, in_dim, kernel_size=1)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mu + std * eps."""
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        h_enc: torch.Tensor,
        h_target: torch.Tensor | None = None,
        sample_noise: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Args:
            h_enc: Encoded feature map (B, C, H, W).
            h_target: Optional target feature map (B, C, H, W) for posterior training.
            sample_noise: Whether to draw random sample or return mean.

        Returns:
            (z_proj, mu, logvar, prior_mu, prior_logvar)
        """
        # Always compute prior p(z | X)
        prior_feat = self.prior_conv(h_enc)
        prior_mu = self.prior_mu(prior_feat)
        prior_logvar = self.prior_logvar(prior_feat)
        prior_logvar = torch.clamp(prior_logvar, min=-10.0, max=10.0)

        if h_target is not None and self.training:
            # Training mode with posterior q(z | X, Y)
            cat_feat = torch.cat([h_enc, h_target], dim=1)
            post_feat = self.post_conv(cat_feat)
            mu = self.post_mu(post_feat)
            logvar = self.post_logvar(post_feat)
            logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        else:
            # Inference mode: sample from prior p(z | X)
            mu = prior_mu
            logvar = prior_logvar

        z = self.reparameterize(mu, logvar) if sample_noise else mu
        z_proj = self.proj_back(z)
        return z_proj, mu, logvar, prior_mu, prior_logvar


class EarthformerProbabilistic(nn.Module):
    """End-to-End Probabilistic Space-Time Transformer with Multi-Task Supervision.

    Args:
        in_frames: Number of input history frames (default: 12).
        forecast_frames: Number of future forecast frames (default: 12).
        in_channels: Input channels (default: 1 for VIL).
        base_dim: Base channel dimension (default: 64).
        latent_dim: Dimensionality of latent Gaussian z (default: 32).
        cuboid_size: Size of 3D attention cuboids (default: (2, 4, 4)).
        enc_depth: Number of encoder Transformer blocks (default: 4).
        dec_depth: Number of decoder Transformer blocks (default: 4).
    """

    def __init__(
        self,
        in_frames: int = 12,
        forecast_frames: int = 12,
        in_channels: int = 1,
        base_dim: int = 64,
        latent_dim: int = 32,
        cuboid_size: tuple[int, int, int] = (2, 4, 4),
        enc_depth: int = 4,
        dec_depth: int = 4,
        use_pattern_branch: bool = True,
        use_latent_cvae: bool = True,
    ) -> None:
        super().__init__()
        self.in_frames = in_frames
        self.forecast_frames = forecast_frames
        self.base_dim = base_dim
        self.use_pattern_branch = use_pattern_branch
        self.use_latent_cvae = use_latent_cvae

        # 1. Spatiotemporal Patch Embedding / Downsampling (4x spatial, 2x temporal)
        self.patch_embed = nn.Sequential(
            nn.Conv3d(
                in_channels,
                base_dim // 2,
                kernel_size=(3, 3, 3),
                stride=(1, 2, 2),
                padding=(1, 1, 1),
            ),
            nn.GroupNorm(8, base_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(
                base_dim // 2,
                base_dim,
                kernel_size=(3, 3, 3),
                stride=(2, 2, 2),
                padding=(1, 1, 1),
            ),
            nn.GroupNorm(8, base_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Target encoder for posterior training q(z | X, Y)
        self.target_embed = nn.Sequential(
            nn.Conv3d(
                in_channels,
                base_dim // 2,
                kernel_size=(3, 3, 3),
                stride=(1, 2, 2),
                padding=(1, 1, 1),
            ),
            nn.GroupNorm(8, base_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(
                base_dim // 2,
                base_dim,
                kernel_size=(3, 3, 3),
                stride=(2, 2, 2),
                padding=(1, 1, 1),
            ),
            nn.GroupNorm(8, base_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # 2. Encoder Transformer Blocks
        self.enc_blocks = nn.ModuleList([
            SpaceTimeTransformerBlock(
                dim=base_dim,
                num_heads=4,
                cuboid_size=cuboid_size,
                mlp_ratio=2.0,
            )
            for _ in range(enc_depth)
        ])

        # 3. Latent CVAE Head (operates on spatial summary of temporal bottleneck)
        self.latent_cvae = GaussianLatentCVAE(in_dim=base_dim, latent_dim=latent_dim)

        # 4. Temporal Adapter: Maps encoder temporal states (T_in // 2) to forecast states (T_out // 2)
        self.temporal_adapter = nn.Conv3d(
            base_dim,
            base_dim,
            kernel_size=(3, 1, 1),
            padding=(1, 0, 0),
        )

        # 5. Decoder Transformer Blocks
        self.dec_blocks = nn.ModuleList([
            SpaceTimeTransformerBlock(
                dim=base_dim,
                num_heads=4,
                cuboid_size=cuboid_size,
                mlp_ratio=2.0,
            )
            for _ in range(dec_depth)
        ])

        # 6. Spatiotemporal Upsampling (4x spatial, 2x temporal back to 12 frames)
        self.upsample = nn.Sequential(
            nn.ConvTranspose3d(
                base_dim,
                base_dim // 2,
                kernel_size=(3, 4, 4),
                stride=(2, 2, 2),
                padding=(1, 1, 1),
            ),
            nn.GroupNorm(8, base_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose3d(
                base_dim // 2,
                base_dim // 2,
                kernel_size=(3, 4, 4),
                stride=(1, 2, 2),
                padding=(1, 1, 1),
            ),
            nn.GroupNorm(8, base_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # 7. Dual Prediction Heads
        self.forecast_head = nn.Conv3d(
            base_dim // 2,
            in_channels,
            kernel_size=(3, 3, 3),
            padding=(1, 1, 1),
        )
        self.pattern_head = nn.Sequential(
            nn.Conv3d(
                base_dim // 2,
                16,
                kernel_size=(3, 3, 3),
                padding=(1, 1, 1),
            ),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x: torch.Tensor,
        target_gt: torch.Tensor | None = None,
        sample_noise: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Args:
            x: Input history frames (B, T_in, C, H, W).
            target_gt: Ground truth future frames (B, T_out, C, H, W) for posterior training.
            sample_noise: Whether to sample from latent Gaussian or use mean.

        Returns:
            Dictionary containing:
              - 'forecast': (B, T_out, C, H, W) in [0, 1]
              - 'pattern_mask': (B, T_out, 1, H, W) probability map in [0, 1]
              - 'mu': Latent posterior mean
              - 'logvar': Latent posterior log-variance
              - 'prior_mu': Latent prior mean
              - 'prior_logvar': Latent prior log-variance
        """
        # x is (B, T, C, H, W) -> permute to (B, C, T, H, W) for Conv3D
        x_3d = x.permute(0, 2, 1, 3, 4)

        # 1. Embed input history
        feat = self.patch_embed(x_3d)  # (B, C_base, T_mid, H_mid, W_mid)
        B, C_base, T_mid, H_mid, W_mid = feat.shape

        # Permute to (B, T, H, W, C) for Space-Time Transformer
        feat_trans = feat.permute(0, 2, 3, 4, 1).contiguous()
        for block in self.enc_blocks:
            feat_trans = block(feat_trans)

        # 2. Latent CVAE Bottleneck or Direct Pass
        mu, logvar, prior_mu, prior_logvar = None, None, None, None
        if self.use_latent_cvae:
            spatial_summary = feat_trans.mean(dim=1).permute(0, 3, 1, 2)  # (B, C_base, H_mid, W_mid)
            target_summary = None
            if target_gt is not None and self.training:
                y_3d = target_gt.permute(0, 2, 1, 3, 4)
                y_feat = self.target_embed(y_3d)
                target_summary = y_feat.mean(dim=2)  # (B, C_base, H_mid, W_mid)

            z_proj, mu, logvar, prior_mu, prior_logvar = self.latent_cvae(
                spatial_summary, target_summary, sample_noise=sample_noise
            )
            # Inject latent z back into temporal tokens
            z_tokens = z_proj.permute(0, 2, 3, 1).unsqueeze(1)  # (B, 1, H_mid, W_mid, C_base)
            dec_tokens = feat_trans + z_tokens
        else:
            dec_tokens = feat_trans

        # 3. Temporal adaptation
        dec_3d = dec_tokens.permute(0, 4, 1, 2, 3).contiguous()
        dec_3d = self.temporal_adapter(dec_3d)
        dec_trans = dec_3d.permute(0, 2, 3, 4, 1).contiguous()

        # 4. Decoder Transformer Blocks
        for block in self.dec_blocks:
            dec_trans = block(dec_trans)

        # 5. Spatiotemporal Upsampling
        dec_upsample_in = dec_trans.permute(0, 4, 1, 2, 3).contiguous()
        high_res = self.upsample(dec_upsample_in)  # (B, C_mid, T_out, H, W)

        # Ensure correct temporal length
        if high_res.shape[2] != self.forecast_frames:
            high_res = F.interpolate(
                high_res,
                size=(self.forecast_frames, x.shape[3], x.shape[4]),
                mode="trilinear",
                align_corners=False,
            )

        # 6. Prediction Heads
        forecast = self.forecast_head(high_res)  # (B, C, T_out, H, W)
        pattern = self.pattern_head(high_res) if self.use_pattern_branch else torch.zeros_like(forecast)

        # Clamp forecast to valid normalized range [0.0, 1.0]
        forecast = torch.clamp(forecast, 0.0, 1.0)

        # Permute back to project standard: (B, T_out, C, H, W)
        forecast_out = forecast.permute(0, 2, 1, 3, 4).contiguous()
        pattern_out = pattern.permute(0, 2, 1, 3, 4).contiguous()

        return {
            "forecast": forecast_out,
            "pattern_mask": pattern_out,
            "mu": mu,
            "logvar": logvar,
            "prior_mu": prior_mu,
            "prior_logvar": prior_logvar,
        }
