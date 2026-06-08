"""Minimal Swin-UNet for video frame prediction.

Windowed self-attention encoder/decoder with U-Net skip connections.
Window sizes (8, 4, 2) at the three resolution levels fit 216x88 cleanly:
    216/8=27, 88/8=11   -> level 0
    108/4=27, 44/4=11   -> level 1
    54/2=27, 22/2=11    -> level 2 (bottleneck)
Same interface as model.ResidualFrameUNet.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _window_partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    """(B, H, W, C) -> (B*nW, ws*ws, C)."""
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, C)


def _window_reverse(windows: torch.Tensor, ws: int, H: int, W: int) -> torch.Tensor:
    """(B*nW, ws*ws, C) -> (B, H, W, C)."""
    B = windows.shape[0] // ((H // ws) * (W // ws))
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    """Windowed multi-head self-attention with relative position bias."""

    def __init__(self, dim: int, window_size: int, num_heads: int):
        super().__init__()
        head_dim = dim // num_heads
        self.num_heads = num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rel_pos_bias = nn.Parameter(torch.zeros((2 * window_size - 1) ** 2, num_heads))
        coords = torch.stack(torch.meshgrid(
            torch.arange(window_size), torch.arange(window_size), indexing="ij"))
        flat = coords.flatten(1)                                   # (2, ws*ws)
        rel = flat[:, :, None] - flat[:, None, :]                  # (2, N, N)
        rel = rel.permute(1, 2, 0).contiguous()                    # (N, N, 2)
        rel[..., 0] += window_size - 1
        rel[..., 1] += window_size - 1
        rel[..., 0] *= 2 * window_size - 1
        self.register_buffer("rel_pos_idx", rel.sum(-1))           # (N, N)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                            # (B_, nH, N, hd)
        attn = (q * self.scale) @ k.transpose(-2, -1)               # (B_, nH, N, N)
        bias = self.rel_pos_bias[self.rel_pos_idx.view(-1)].view(N, N, -1)
        attn = attn + bias.permute(2, 0, 1).unsqueeze(0)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(out)


class SwinBlock(nn.Module):
    """LayerNorm -> (S)W-MSA -> LayerNorm -> MLP, with residuals."""

    def __init__(self, dim: int, num_heads: int, window_size: int,
                 shift_size: int = 0, mlp_ratio: float = 4.0):
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, W, C)
        shortcut = x
        x = self.norm1(x)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        H, W = x.shape[1], x.shape[2]
        windows = _window_partition(x, self.window_size)
        attn = self.attn(windows)
        x = _window_reverse(attn, self.window_size, H, W)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class TemporalAttentionBlock(nn.Module):
    """Per-(H,W) attention across the K temporal positions.

    Input/output: (B, K, D, H, W). Tokens at each (b,h,w) site are the K
    temporal feature vectors of dim D. Standard pre-norm transformer block:
    LN -> MHA -> residual; LN -> MLP -> residual. With K=5 tokens this is
    cheap and gives the network an explicit temporal mixer.
    """

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} not divisible by num_heads {num_heads}"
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
        # x: (B, K, D, H, W)
        B, K, D, H, W = x.shape
        tok = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, K, D)
        n1 = self.norm1(tok)
        # manual MHA: avoid SDPA kernel-config issues with very large batch dim.
        qkv = self.qkv(n1).reshape(-1, K, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k_, v = qkv[0], qkv[1], qkv[2]                                  # (N, nH, K, hd)
        attn = (q * self.scale) @ k_.transpose(-2, -1)                      # (N, nH, K, K)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(-1, K, D)                  # (N, K, D)
        tok = tok + self.proj(out)
        tok = tok + self.mlp(self.norm2(tok))
        return tok.view(B, H, W, K, D).permute(0, 3, 4, 1, 2).contiguous()


class SwinStage(nn.Module):
    """Stack of Swin blocks alternating non-shifted / shifted."""

    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinBlock(dim, num_heads, window_size,
                      shift_size=0 if i % 2 == 0 else window_size // 2)
            for i in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # NCHW -> NHWC -> blocks -> NCHW
        x = x.permute(0, 2, 3, 1)
        for blk in self.blocks:
            x = blk(x)
        return x.permute(0, 3, 1, 2).contiguous()


class SwinUNet(nn.Module):
    """Minimal Swin-UNet: same I/O contract as ResidualFrameUNet."""

    def __init__(self, k: int = 5, base: int = 48, predict_delta: bool = False,
                 temporal_context: bool = False, channels: int = 1, depth: int = 2,
                 window_sizes: tuple[int, int, int] = (8, 4, 2),
                 temporal_attention: bool = False, temporal_attn_heads: int = 4,
                 probabilistic: bool = False):
        super().__init__()
        self.k = k
        self.predict_delta = predict_delta
        self.temporal_context = temporal_context
        self.temporal_attention = temporal_attention
        self.channels = channels
        self.probabilistic = probabilistic
        ws0, ws1, ws2 = window_sizes

        if temporal_attention:
            # Per-frame shared stem then temporal attention; take last-timestep features.
            self.per_frame_stem = nn.Conv2d(channels, base, 3, padding=1)
            self.temporal_attn = TemporalAttentionBlock(base, num_heads=temporal_attn_heads)
        else:
            in_c = k * channels + ((k - 1) * channels if temporal_context else 0)
            self.stem = nn.Conv2d(in_c, base, 3, padding=1)

        self.enc1 = SwinStage(base, depth=depth, num_heads=4, window_size=ws0)
        self.down1 = nn.Conv2d(base, base * 2, 2, stride=2)
        self.enc2 = SwinStage(base * 2, depth=depth, num_heads=4, window_size=ws1)
        self.down2 = nn.Conv2d(base * 2, base * 4, 2, stride=2)
        self.bot = SwinStage(base * 4, depth=depth, num_heads=8, window_size=ws2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.proj_d2 = nn.Conv2d(base * 4, base * 2, 1)
        self.dec2 = SwinStage(base * 2, depth=depth, num_heads=4, window_size=ws1)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.proj_d1 = nn.Conv2d(base * 2, base, 1)
        self.dec1 = SwinStage(base, depth=depth, num_heads=4, window_size=ws0)
        # Probabilistic head: output mean + log-variance per pixel/channel.
        head_out = channels * (2 if probabilistic else 1)
        self.head = nn.Conv2d(base, head_out, 1)

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        B, K, C, H, W = past.shape
        last = past[:, -1]
        if self.temporal_attention:
            # per-frame features -> temporal attention -> take last timestep.
            # Wrap temporal attention in gradient checkpointing to bound activation
            # memory (the (B,K,D,H,W) tensor and per-(H,W) MHA attn matrix are large).
            stem_in = past.reshape(B * K, C, H, W)
            stem_out = self.per_frame_stem(stem_in).view(B, K, -1, H, W)
            if self.training:
                stem_out = checkpoint(self.temporal_attn, stem_out, use_reentrant=False)
            else:
                stem_out = self.temporal_attn(stem_out)
            x = stem_out[:, -1]                                      # (B, base, H, W)
        else:
            x = past.reshape(B, K * C, H, W)
            if self.temporal_context:
                diffs = past[:, 1:] - past[:, :-1]
                x = torch.cat([x, diffs.reshape(B, (K - 1) * C, H, W)], dim=1)
            x = self.stem(x)
        e1 = self.enc1(x)                                # (B, base, H, W)
        e2 = self.enc2(self.down1(e1))                   # (B, 2*base, H/2, W/2)
        b = self.bot(self.down2(e2))                     # (B, 4*base, H/4, W/4)
        d2 = self.proj_d2(torch.cat([self.up2(b), e2], dim=1))
        d2 = self.dec2(d2)
        d1 = self.proj_d1(torch.cat([self.up1(d2), e1], dim=1))
        d1 = self.dec1(d1)
        out = self.head(d1)
        if self.probabilistic:
            # split into mean and log-variance halves along the channel dim
            delta = out[:, :self.channels]
            # the log-variance is an attribute we expose via predict_dist.
            self._last_log_var = out[:, self.channels:]
        else:
            delta = out
            self._last_log_var = None
        if self.predict_delta:
            return delta
        return torch.clamp(last + delta, 0.0, 1.0)

    def predict_dist(self, past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (delta_mean, delta_log_variance). Requires probabilistic=True."""
        if not self.probabilistic:
            raise RuntimeError("predict_dist requires probabilistic=True")
        delta = self.forward(past)
        return delta, self._last_log_var
