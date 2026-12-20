"""Convolutional LSTM Cell implementation.

Based on:
    Shi et al., "Convolutional LSTM Network: A Machine Learning Approach
    for Precipitation Nowcasting", NeurIPS 2015.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    """Convolutional LSTM cell.

    Computes input, forget, cell, and output gates using 2D convolutions
    on the channel-wise concatenation of the input tensor and the previous hidden state.

    Args:
        in_channels: Number of channels in the input tensor.
        hidden_channels: Number of channels in the hidden and cell states.
        kernel_size: Size of the convolving kernel (int or tuple of two ints).
        bias: Whether to add a learnable bias to the convolutions. Default: True.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size

        if isinstance(kernel_size, tuple):
            padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        else:
            padding = kernel_size // 2

        # A single 2D convolution computes all 4 gates (i, f, c_tilde, o) simultaneously
        self.conv = nn.Conv2d(
            in_channels=in_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
        )

    def forward(
        self,
        x: torch.Tensor,
        prev_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Process one time step.

        Args:
            x: Input tensor at the current time step with shape (B, C_in, H, W).
            prev_state: Tuple of (h_prev, c_prev), each with shape (B, hidden_channels, H, W).
                        If None, both states are initialized to zeros on x.device.

        Returns:
            (h_next, c_next): Next hidden state and cell state, each of shape (B, hidden_channels, H, W).
        """
        B, _, H, W = x.shape

        if prev_state is None:
            h_prev = torch.zeros(
                B, self.hidden_channels, H, W, device=x.device, dtype=x.dtype
            )
            c_prev = torch.zeros(
                B, self.hidden_channels, H, W, device=x.device, dtype=x.dtype
            )
        else:
            h_prev, c_prev = prev_state

        # Concatenate input and previous hidden state along the channel dimension
        combined = torch.cat([x, h_prev], dim=1)  # (B, C_in + hidden_channels, H, W)

        # Compute all 4 gates at once
        gates = self.conv(combined)  # (B, 4 * hidden_channels, H, W)

        # Split into input, forget, candidate cell, and output gates
        i, f, c_tilde, o = gates.chunk(4, dim=1)

        # Gate activations
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        c_tilde = torch.tanh(c_tilde)
        o = torch.sigmoid(o)

        # Cell state update
        c_next = f * c_prev + i * c_tilde

        # Hidden state
        h_next = o * torch.tanh(c_next)

        return h_next, c_next
