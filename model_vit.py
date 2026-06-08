"""ViT-UNet for next-frame prediction.

Patch-based vision transformer with full global self-attention, plus a 3x3 conv
stem and a skip connection that fuses stem features with the upsampled
transformer output. Same I/O contract as ResidualFrameUNet / SwinUNet.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ViTBlock(nn.Module):
    """Pre-norm ViT block: LN -> MHA -> residual; LN -> MLP -> residual.

    Manual attention to avoid SDPA-kernel surprises with our token counts.
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D)
        B, N, D = x.shape
        n1 = self.norm1(x)
        qkv = self.qkv(n1).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class ViTUNet(nn.Module):
    def __init__(self, k: int = 5, base: int = 96, predict_delta: bool = False,
                 temporal_context: bool = False, channels: int = 1,
                 depth: int = 6, num_heads: int = 4, patch_size: int = 8,
                 img_size: tuple[int, int] = (216, 88)):
        super().__init__()
        self.k = k
        self.predict_delta = predict_delta
        self.temporal_context = temporal_context
        self.channels = channels
        H, W = img_size
        Hp, Wp = H // patch_size, W // patch_size
        in_c = k * channels + ((k - 1) * channels if temporal_context else 0)
        self.stem = nn.Conv2d(in_c, base, 3, padding=1)
        self.patch = nn.Conv2d(base, base, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, Hp * Wp, base))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([ViTBlock(base, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(base)
        self.unpatch = nn.ConvTranspose2d(base, base, kernel_size=patch_size, stride=patch_size)
        self.fuse = nn.Conv2d(base * 2, base, 1)
        self.head = nn.Conv2d(base, channels, 1)
        self.Hp, self.Wp = Hp, Wp

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        B, K, C, H, W = past.shape
        x = past.reshape(B, K * C, H, W)
        if self.temporal_context:
            diffs = past[:, 1:] - past[:, :-1]
            x = torch.cat([x, diffs.reshape(B, (K - 1) * C, H, W)], dim=1)
        last = past[:, -1]
        s = self.stem(x)
        p = self.patch(s)                                          # (B, base, Hp, Wp)
        tok = p.flatten(2).transpose(1, 2) + self.pos_embed         # (B, N, base)
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok)
        spatial = tok.transpose(1, 2).reshape(B, -1, self.Hp, self.Wp)
        u = self.unpatch(spatial)
        f = self.fuse(torch.cat([s, u], dim=1))
        delta = self.head(f)
        if self.predict_delta:
            return delta
        return torch.clamp(last + delta, 0.0, 1.0)
