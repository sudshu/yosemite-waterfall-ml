"""Fourier Neural Operator for next-frame prediction.

Spectral convolution layers (FFT -> learnable complex weights on truncated
Fourier modes -> IFFT) with a parallel point-wise (1x1 conv) skip branch.
Same I/O contract as ResidualFrameUNet / SwinUNet.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """2D spectral convolution: multiply truncated FFT by complex weights."""

    def __init__(self, in_c: int, out_c: int, modes_x: int, modes_y: int):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.modes_x = modes_x
        self.modes_y = modes_y
        scale = 1.0 / (in_c * out_c)
        # Two complex weight tensors for the two regions of the rfft2 output
        # we keep: top-left (low-freq corner) and bottom-left (high vertical wave-numbers).
        self.weights1 = nn.Parameter(scale * torch.randn(in_c, out_c, modes_x, modes_y, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.randn(in_c, out_c, modes_x, modes_y, dtype=torch.cfloat))

    @staticmethod
    def _compl_mul2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x)                                  # (B, C, H, W//2+1) complex
        out_ft = torch.zeros(B, self.out_c, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        mx = min(self.modes_x, H)
        my = min(self.modes_y, W // 2 + 1)
        out_ft[:, :, :mx, :my] = self._compl_mul2d(x_ft[:, :, :mx, :my], self.weights1[:, :, :mx, :my])
        out_ft[:, :, -mx:, :my] = self._compl_mul2d(x_ft[:, :, -mx:, :my], self.weights2[:, :, :mx, :my])
        return torch.fft.irfft2(out_ft, s=(H, W))


class FNOBlock(nn.Module):
    def __init__(self, dim: int, modes_x: int, modes_y: int):
        super().__init__()
        self.spec = SpectralConv2d(dim, dim, modes_x, modes_y)
        self.w = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.spec(x) + self.w(x))


class FNOUNet(nn.Module):
    def __init__(self, k: int = 5, base: int = 24, predict_delta: bool = False,
                 temporal_context: bool = False, channels: int = 1,
                 depth: int = 4, modes_x: int = 16, modes_y: int = 16):
        super().__init__()
        self.k = k
        self.predict_delta = predict_delta
        self.temporal_context = temporal_context
        self.channels = channels
        in_c = k * channels + ((k - 1) * channels if temporal_context else 0)
        self.lift = nn.Conv2d(in_c, base, 3, padding=1)
        self.blocks = nn.ModuleList([FNOBlock(base, modes_x, modes_y) for _ in range(depth)])
        self.proj1 = nn.Conv2d(base, base * 2, 1)
        self.proj2 = nn.Conv2d(base * 2, channels, 1)

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        B, K, C, H, W = past.shape
        x = past.reshape(B, K * C, H, W)
        if self.temporal_context:
            diffs = past[:, 1:] - past[:, :-1]
            x = torch.cat([x, diffs.reshape(B, (K - 1) * C, H, W)], dim=1)
        last = past[:, -1]
        x = self.lift(x)
        for blk in self.blocks:
            x = blk(x)
        delta = self.proj2(F.gelu(self.proj1(x)))
        if self.predict_delta:
            return delta
        return torch.clamp(last + delta, 0.0, 1.0)
