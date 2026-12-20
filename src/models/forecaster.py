"""Spatiotemporal Forecaster models: ConvLSTMForecaster and PersistenceModel."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.convlstm_cell import ConvLSTMCell


class SpatialEncoder(nn.Module):
    """Spatial feature extractor using strided 2D convolutions.

    Downsamples spatial resolution by 4x (e.g. from H x W to H/4 x W/4)
    and expands channel depth from in_channels to base_channels * 2.

    Args:
        in_channels: Number of input channels (typically 1 for VIL).
        base_channels: Number of base feature channels (e.g., 32).
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        # Block 1: (B, in_channels, H, W) -> (B, base_channels, H/2, W/2)
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Block 2: (B, base_channels, H/2, W/2) -> (B, base_channels * 2, H/4, W/4)
        self.block2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:

            x: (B, in_channels, H, W)

        Returns:
            (B, base_channels * 2, H/4, W/4)
        """
        x = self.block1(x)
        x = self.block2(x)
        return x


class SpatialDecoder(nn.Module):
    """Spatial decoder using transposed 2D convolutions.

    Upsamples spatial resolution by 4x (e.g. from H/4 x W/4 back to H x W)
    and produces a single-channel spatial map.

    Args:
        in_channels: Input channel depth (e.g., 64).
        out_channels: Output channel depth (default 1).
        apply_sigmoid: If True, applies sigmoid activation to constrain outputs
            to [0, 1] (suitable for normalized VIL). If False, outputs unconstrained
            raw logits (suitable for pattern cross-entropy loss).
    """

    def __init__(
        self,
        in_channels: int = 64,
        out_channels: int = 1,
        apply_sigmoid: bool = True,
    ) -> None:
        super().__init__()
        # Block 1: (B, in_channels, H/4, W/4) -> (B, in_channels // 2, H/2, W/2)
        self.block1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(in_channels // 2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Block 2: (B, in_channels // 2, H/2, W/2) -> (B, out_channels, H, W)
        self.block2 = nn.ConvTranspose2d(
            in_channels // 2, out_channels, kernel_size=4, stride=2, padding=1
        )
        self.apply_sigmoid = apply_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:

            x: (B, in_channels, H/4, W/4)

        Returns:
            (B, out_channels, H, W)
        """
        x = self.block1(x)
        x = self.block2(x)
        if self.apply_sigmoid:
            x = torch.sigmoid(x)
        return x


class GaussianLatentHead(nn.Module):
    """Spatial Gaussian latent head that predicts mu and log(sigma^2) and injects noise.

    Uses the reparameterization trick:
        z = mu + exp(0.5 * logvar) * eps, where eps ~ N(0, I)

    Args:
        in_channels: Channel depth of input hidden state (e.g., 64).
        latent_channels: Dimensionality of spatial Gaussian latent z (default: 16).
    """

    def __init__(self, in_channels: int = 64, latent_channels: int = 16) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.conv_mu = nn.Conv2d(in_channels, latent_channels, kernel_size=3, padding=1)
        self.conv_logvar = nn.Conv2d(
            in_channels, latent_channels, kernel_size=3, padding=1
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z via reparameterization trick: z = mu + std * eps."""
        # Clamp logvar to prevent numerical instabilities / exp overflow
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self, h: torch.Tensor, sample_noise: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Args:
            h: Hidden state tensor of shape (B, in_channels, H, W).
            sample_noise: If True, draws stochastic sample eps ~ N(0, I).
                          If False, returns mean mu deterministically.

        Returns:
            Tuple of (z, mu, logvar), each of shape (B, latent_channels, H, W).
        """
        mu = self.conv_mu(h)
        logvar = self.conv_logvar(h)
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        z = self.reparameterize(mu, logvar) if sample_noise else mu
        return z, mu, logvar


class ConvLSTMForecaster(nn.Module):
    """Unified ConvLSTM Encoder-Forecaster with optional auxiliary pattern branch
    and optional probabilistic Gaussian latent head.

    Covers experiment regimes:
      - E1 (Standard Forecaster): `use_pattern_branch = False`, `use_probabilistic = False`
      - E2 (Pattern-Aware Forecaster): `use_pattern_branch = True`, `use_probabilistic = False`
      - E3 (Probabilistic Forecaster): `use_probabilistic = True`

    Args:
        in_channels: Number of input frame channels (1 for VIL).
        hidden_dims: List of channel dimensions for stacked ConvLSTM layers.
        kernel_size: ConvLSTM convolution kernel size (int or tuple).
        input_frames: Number of historical observation frames (T_in = 12).
        forecast_frames: Number of future forecast rollout frames (T_out = 12).
        img_size: Expected spatial resolution tuple (H, W).
        use_pattern_branch: Whether to attach the auxiliary pattern decoder.
        use_probabilistic: Whether to introduce Gaussian noise via latent head.
        latent_channels: Dimensionality of spatial Gaussian latent z (default: 16).
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_dims: list[int] | tuple[int, ...] = (64, 64, 64),
        kernel_size: int | tuple[int, int] = 3,
        input_frames: int = 12,
        forecast_frames: int = 12,
        img_size: tuple[int, int] = (256, 256),
        use_pattern_branch: bool = False,
        use_probabilistic: bool = False,
        latent_channels: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dims = list(hidden_dims)
        self.kernel_size = (
            tuple(kernel_size) if isinstance(kernel_size, list) else kernel_size
        )
        self.input_frames = input_frames
        self.forecast_frames = forecast_frames
        self.img_size = img_size
        self.use_pattern_branch = use_pattern_branch
        self.use_probabilistic = use_probabilistic
        self.latent_channels = latent_channels

        base_channels = self.hidden_dims[0] // 2
        self.spatial_encoder = SpatialEncoder(
            in_channels=in_channels, base_channels=base_channels
        )
        encoder_out_channels = base_channels * 2

        # Stacked ConvLSTM layers for temporal encoding
        self.encoder_lstm_layers = nn.ModuleList()
        for i, hdim in enumerate(self.hidden_dims):
            cell_in = encoder_out_channels if i == 0 else self.hidden_dims[i - 1]
            self.encoder_lstm_layers.append(
                ConvLSTMCell(cell_in, hdim, kernel_size=self.kernel_size)
            )

        # Stacked ConvLSTM layers for autoregressive temporal decoding
        self.decoder_lstm_layers = nn.ModuleList()
        for i, hdim in enumerate(self.hidden_dims):
            cell_in = encoder_out_channels if i == 0 else self.hidden_dims[i - 1]
            self.decoder_lstm_layers.append(
                ConvLSTMCell(cell_in, hdim, kernel_size=self.kernel_size)
            )

        # Bridge: maps last encoder hidden state to decoder input feature channels
        self.decoder_input_proj = nn.Conv2d(
            self.hidden_dims[-1], encoder_out_channels, kernel_size=1
        )

        # Optional probabilistic Gaussian latent head
        if self.use_probabilistic:
            self.latent_head = GaussianLatentHead(
                in_channels=self.hidden_dims[-1],
                latent_channels=self.latent_channels,
            )
            decoder_features_in = self.hidden_dims[-1] + self.latent_channels
        else:
            self.latent_head = None
            decoder_features_in = self.hidden_dims[-1]

        # Primary forecast spatial decoder (outputs [0, 1] normalized VIL)
        self.forecast_decoder = SpatialDecoder(
            in_channels=decoder_features_in,
            out_channels=1,
            apply_sigmoid=True,
        )

        # Optional auxiliary pattern spatial decoder (outputs raw logits)
        if self.use_pattern_branch:
            self.pattern_decoder = SpatialDecoder(
                in_channels=decoder_features_in,
                out_channels=1,
                apply_sigmoid=False,
            )
        else:
            self.pattern_decoder = None

    def forward(
        self, x: torch.Tensor, sample_noise: bool = True
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input sequence tensor of shape (B, T_in, C, H, W).
            sample_noise: Whether to sample Gaussian noise in probabilistic mode.
                If False, the deterministic mean latent mu is used.

        Returns:
            Dictionary containing:
              - "pred_vil": (B, T_out, 1, H, W) normalized VIL predictions in [0, 1].
              - "pred_pattern": (B, T_out, 1, H, W) raw logits (if use_pattern_branch=True).
              - "latent_mu": (B, T_out, latent_channels, H/4, W/4) (if use_probabilistic=True).
              - "latent_logvar": (B, T_out, latent_channels, H/4, W/4) (if use_probabilistic=True).
        """
        B, T_in, _, _, _ = x.shape

        # === 1. ENCODING PHASE ===
        encoder_states: list[tuple[torch.Tensor, torch.Tensor] | None] = [
            None
        ] * len(self.encoder_lstm_layers)

        for t in range(T_in):
            frame = x[:, t]  # (B, 1, H, W)
            features = self.spatial_encoder(frame)  # (B, encoder_out_channels, H/4, W/4)

            current_input = features
            for layer_idx, lstm_cell in enumerate(self.encoder_lstm_layers):
                h, c = lstm_cell(current_input, encoder_states[layer_idx])
                encoder_states[layer_idx] = (h, c)
                current_input = h

        # === 2. DECODING PHASE (Autoregressive Rollout) ===
        decoder_states: list[tuple[torch.Tensor, torch.Tensor] | None] = list(
            encoder_states
        )

        forecast_frames: list[torch.Tensor] = []
        pattern_frames: list[torch.Tensor] = []
        latent_mu_list: list[torch.Tensor] = []
        latent_logvar_list: list[torch.Tensor] = []

        # Initial decoder input projected from final encoder layer's hidden state
        last_encoder_h = encoder_states[-1][0]  # type: ignore[index]
        decoder_input = self.decoder_input_proj(last_encoder_h)

        for _ in range(self.forecast_frames):
            current_input = decoder_input
            for layer_idx, lstm_cell in enumerate(self.decoder_lstm_layers):
                h, c = lstm_cell(current_input, decoder_states[layer_idx])
                decoder_states[layer_idx] = (h, c)
                current_input = h

            last_decoder_h = decoder_states[-1][0]  # type: ignore[index]

            # Probabilistic Gaussian Latent injection
            if self.use_probabilistic and self.latent_head is not None:
                z, mu, logvar = self.latent_head(last_decoder_h, sample_noise=sample_noise)
                decode_feat = torch.cat([last_decoder_h, z], dim=1)
                latent_mu_list.append(mu)
                latent_logvar_list.append(logvar)
            else:
                decode_feat = last_decoder_h

            # Primary forecast frame [0, 1]
            pred_frame = self.forecast_decoder(decode_feat)
            forecast_frames.append(pred_frame)

            # Auxiliary pattern logits
            if self.use_pattern_branch and self.pattern_decoder is not None:
                pattern_logits = self.pattern_decoder(decode_feat)
                pattern_frames.append(pattern_logits)

            # Issue 11 fix: removed .detach() so gradients can flow back through
            # the spatial encoder via the autoregressive re-encoding path.
            decoder_input = self.spatial_encoder(pred_frame)

        result: dict[str, torch.Tensor] = {
            "pred_vil": torch.stack(forecast_frames, dim=1),
        }

        if self.use_pattern_branch:
            result["pred_pattern"] = torch.stack(pattern_frames, dim=1)

        if self.use_probabilistic:
            result["latent_mu"] = torch.stack(latent_mu_list, dim=1)
            result["latent_logvar"] = torch.stack(latent_logvar_list, dim=1)

        return result

    def sample_ensemble(
        self, x: torch.Tensor, num_samples: int = 10
    ) -> torch.Tensor:
        """Generate an ensemble of Monte Carlo stochastic forecast rollouts.

        Args:
            x: Input sequence tensor of shape (B, T_in, C, H, W).
            num_samples: Number of stochastic ensemble members to draw.

        Returns:
            Ensemble tensor of shape (B, num_samples, T_out, C, H, W).
        """
        samples: list[torch.Tensor] = []
        for _ in range(num_samples):
            out = self.forward(x, sample_noise=True)
            samples.append(out["pred_vil"])
        # Stack into (B, num_samples, T_out, C, H, W)
        return torch.stack(samples, dim=1)


class PersistenceModel(nn.Module):
    """E0 Baseline: Repeats the last observed input frame across all forecast steps.

    Non-trainable reference benchmark.
    """

    def __init__(self, forecast_frames: int = 12) -> None:
        super().__init__()
        self.forecast_frames = forecast_frames

    def forward(
        self, x: torch.Tensor, forecast_frames: int | None = None
    ) -> dict[str, torch.Tensor]:
        """Args:

            x: Input sequence of shape (B, T_in, C, H, W).
            forecast_frames: Optional override for the number of steps to roll out.

        Returns:
            Dictionary with "pred_vil" of shape (B, T_out, C, H, W).
        """
        steps = forecast_frames if forecast_frames is not None else self.forecast_frames
        last_frame = x[:, -1:]  # (B, 1, C, H, W)
        pred = last_frame.repeat(1, steps, 1, 1, 1)
        return {"pred_vil": pred}


def build_model(config: dict[str, Any]) -> nn.Module:
    """Build model instance from a configuration dictionary.

    Supports both full experiment configs (with top-level 'model' key)
    and direct model sub-dictionaries.

    Args:
        config: Configuration dictionary.

    Returns:
        Instantiated nn.Module (ConvLSTMForecaster or PersistenceModel).
    """
    model_cfg = config.get("model", config)
    name = model_cfg.get("name", "ConvLSTMForecaster")

    if name == "PersistenceModel":
        forecast_frames = model_cfg.get("forecast_frames", 12)
        return PersistenceModel(forecast_frames=forecast_frames)

    # ConvLSTMForecaster (supports standard, PatternAware, and Probabilistic variants)
    in_channels = model_cfg.get("in_channels", 1)
    hidden_dims = model_cfg.get("hidden_dims", [64, 64, 64])
    kernel_size = model_cfg.get("kernel_size", 3)
    if isinstance(kernel_size, list):
        kernel_size = tuple(kernel_size)
    input_frames = model_cfg.get("input_frames", 12)
    forecast_frames = model_cfg.get("forecast_frames", 12)
    img_size = tuple(model_cfg.get("img_size", (256, 256)))
    use_pattern_branch = model_cfg.get("use_pattern_branch", False)
    use_probabilistic = model_cfg.get("use_probabilistic", False)
    latent_channels = model_cfg.get("latent_channels", 16)

    # Name-based aliases
    if name in ("PatternAwareForecaster", "ProbabilisticPatternForecaster"):
        use_pattern_branch = True
    if name in ("ProbabilisticForecaster", "ProbabilisticPatternForecaster"):
        use_probabilistic = True

    return ConvLSTMForecaster(
        in_channels=in_channels,
        hidden_dims=hidden_dims,
        kernel_size=kernel_size,
        input_frames=input_frames,
        forecast_frames=forecast_frames,
        img_size=img_size,
        use_pattern_branch=use_pattern_branch,
        use_probabilistic=use_probabilistic,
        latent_channels=latent_channels,
    )
