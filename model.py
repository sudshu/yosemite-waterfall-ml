"""Small residual UNet for next-frame prediction.

Input: K stacked frames (K*3 channels). Output: residual added to the last frame -> prediction.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def conv_block(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1),
        nn.GroupNorm(8, out_c),
        nn.GELU(),
        nn.Conv2d(out_c, out_c, 3, padding=1),
        nn.GroupNorm(8, out_c),
        nn.GELU(),
    )


class ResidualFrameUNet(nn.Module):
    """3-level UNet predicting residual over the last input frame.

    If predict_delta is True, forward returns the raw delta (frame_{t+1} - last)
    instead of the reconstructed frame. Loss is then computed against the
    target delta directly, so the model is graded purely on the motion signal
    (persistence-removed).
    """

    def __init__(self, k: int = 5, base: int = 32, predict_delta: bool = False,
                 temporal_context: bool = False, channels: int = 3):
        super().__init__()
        self.k = k
        self.predict_delta = predict_delta
        self.temporal_context = temporal_context
        self.channels = channels
        # If temporal_context, append (K-1) pairwise differences as extra channels.
        in_c = k * channels + ((k - 1) * channels if temporal_context else 0)
        self.enc1 = conv_block(in_c, base)
        self.enc2 = conv_block(base, base * 2)
        self.enc3 = conv_block(base * 2, base * 4)
        self.bot = conv_block(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = conv_block(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = conv_block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = conv_block(base * 2, base)
        self.head = nn.Conv2d(base, channels, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        # past: (B, K, 3, H, W)
        b, k, c, h, w = past.shape
        x = past.reshape(b, k * c, h, w)
        if self.temporal_context:
            # pairwise temporal differences: (B, K-1, 3, H, W) -> flatten on channel
            diffs = past[:, 1:] - past[:, :-1]
            x = torch.cat([x, diffs.reshape(b, (k - 1) * c, h, w)], dim=1)
        last = past[:, -1]  # (B, 3, H, W)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b_ = self.bot(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b_), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        delta = self.head(d1)
        if self.predict_delta:
            return delta
        return torch.clamp(last + delta, 0.0, 1.0)
