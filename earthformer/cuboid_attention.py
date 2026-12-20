"""Space-Time Cuboid Attention and Transformer Blocks.

Implements the core Cuboid Self-Attention mechanism and Global Vector Message Passing
from the Earthformer architecture (Amazon Science / NeurIPS 2022).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CuboidSelfAttention(nn.Module):
    """Local Space-Time Cuboid Self-Attention with Global Vector Communication.

    Decomposes 4D spatiotemporal representations (T, H, W, C) into non-overlapping
    3D cuboids (p_t, p_h, p_w) to compute self-attention with O(N) linear space-time
    scaling, connected globally by shared atmospheric context vectors.

    Args:
        dim: Feature channel dimension.
        num_heads: Number of attention heads.
        cuboid_size: (p_t, p_h, p_w) dimensions for each local cuboid.
        num_global_vectors: Number of global tokens for inter-cuboid context exchange.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        cuboid_size: tuple[int, int, int] = (2, 4, 4),
        num_global_vectors: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.cuboid_size = cuboid_size
        self.num_global_vectors = num_global_vectors

        # Local cuboid self-attention projections
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj_out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        # Global vector interactions (cross-attention)
        if num_global_vectors > 0:
            self.global_vectors = nn.Parameter(torch.randn(1, num_global_vectors, dim) * 0.02)
            self.global_q = nn.Linear(dim, dim, bias=False)
            self.global_kv = nn.Linear(dim, dim * 2, bias=False)
            self.global_proj = nn.Linear(dim, dim)

    def _partition_cuboids(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Partition (B, T, H, W, C) into (B * num_cuboids, p_t * p_h * p_w, C)."""
        B, T, H, W, C = x.shape
        p_t, p_h, p_w = self.cuboid_size

        # Pad spatial/temporal if not divisible
        pad_t = (p_t - T % p_t) % p_t
        pad_h = (p_h - H % p_h) % p_h
        pad_w = (p_w - W % p_w) % p_w

        if pad_t > 0 or pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_t))
            _, T, H, W, _ = x.shape

        n_t, n_h, n_w = T // p_t, H // p_h, W // p_w
        # Reshape to (B, n_t, p_t, n_h, p_h, n_w, p_w, C)
        x = x.view(B, n_t, p_t, n_h, p_h, n_w, p_w, C)
        # Permute to (B, n_t, n_h, n_w, p_t, p_h, p_w, C)
        x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
        # Flatten cuboids: (B * n_cuboids, tokens_per_cuboid, C)
        tokens_per_cuboid = p_t * p_h * p_w
        num_cuboids = n_t * n_h * n_w
        x_cuboids = x.view(B * num_cuboids, tokens_per_cuboid, C)

        return x_cuboids, (B, T, H, W, n_t, n_h, n_w)

    def _merge_cuboids(
        self, x: torch.Tensor, shape_info: tuple[int, ...]
    ) -> torch.Tensor:
        """Merge (B * num_cuboids, tokens_per_cuboid, C) back to (B, T, H, W, C)."""
        B, T, H, W, n_t, n_h, n_w = shape_info
        p_t, p_h, p_w = self.cuboid_size
        C = self.dim

        # Reshape to (B, n_t, n_h, n_w, p_t, p_h, p_w, C)
        x = x.view(B, n_t, n_h, n_w, p_t, p_h, p_w, C)
        # Permute back to (B, n_t, p_t, n_h, p_h, n_w, p_w, C)
        x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
        # Reshape to (B, T, H, W, C)
        x = x.view(B, T, H, W, C)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: Spatiotemporal tensor of shape (B, T, H, W, C).

        Returns:
            Output tensor of shape (B, T, H, W, C).
        """
        orig_T, orig_H, orig_W = x.shape[1], x.shape[2], x.shape[3]
        cuboids, shape_info = self._partition_cuboids(x)
        N_total, L, C = cuboids.shape  # N_total = B * num_cuboids, L = p_t * p_h * p_w

        # 1. Local Cuboid Self-Attention
        qkv = self.qkv(cuboids).reshape(N_total, L, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, N_total, heads, L, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(N_total, L, C)
        out = self.proj_out(out)

        # Merge cuboids back to (B, T, H, W, C)
        merged = self._merge_cuboids(out, shape_info)

        # Un-pad if necessary
        merged = merged[:, :orig_T, :orig_H, :orig_W, :]

        # 2. Global Vector Communication
        if self.num_global_vectors > 0:
            B = x.shape[0]
            # Spatial-temporal summary per batch
            spatial_summary = merged.mean(dim=(1, 2, 3), keepdim=True)  # (B, 1, 1, 1, C)
            gv = self.global_vectors.expand(B, -1, -1)  # (B, N_g, C)

            # Global vectors attend to spatial summary
            g_q = self.global_q(gv)
            g_kv = self.global_kv(spatial_summary.squeeze(1).squeeze(1))  # (B, 1, 2*C)
            g_k, g_v = g_kv.chunk(2, dim=-1)

            g_attn = (g_q @ g_k.transpose(-2, -1)) * (1.0 / math.sqrt(C))
            g_attn = g_attn.softmax(dim=-1)
            g_out = self.global_proj(g_attn @ g_v)  # (B, N_g, C)

            # Broadcast global context back to local cuboids
            global_context = g_out.mean(dim=1, keepdim=True).unsqueeze(1).unsqueeze(1)
            merged = merged + global_context

        return merged


class SpaceTimeTransformerBlock(nn.Module):
    """Complete Transformer block with LayerNorm, Cuboid Attention, and MLP."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        cuboid_size: tuple[int, int, int] = (2, 4, 4),
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CuboidSelfAttention(
            dim=dim,
            num_heads=num_heads,
            cuboid_size=cuboid_size,
            num_global_vectors=4,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, H, W, C)
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
