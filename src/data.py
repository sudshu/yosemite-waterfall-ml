"""Frame-prediction dataset for the waterfall clip.

Sample: K consecutive past frames (t-K+1 .. t) -> next frame (t+1).
Temporal 60/20/20 split over the time axis, deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def make_splits(num_frames: int, k: int, train_frac: float = 0.6, val_frac: float = 0.2,
                rollout_steps: int = 1) -> SplitIndices:
    """Return arrays of valid t-indices per split.

    A sample at index t requires frames [t-K+1, t+R]. Valid t in [K-1, T-1-R].
    Splits are contiguous in time to avoid leakage across past->future boundaries.
    """
    valid_lo = k - 1
    valid_hi = num_frames - 1 - rollout_steps
    n_valid = valid_hi - valid_lo + 1
    n_train = int(round(train_frac * n_valid))
    n_val = int(round(val_frac * n_valid))
    train = np.arange(valid_lo, valid_lo + n_train)
    val = np.arange(valid_lo + n_train, valid_lo + n_train + n_val)
    test = np.arange(valid_lo + n_train + n_val, valid_hi + 1)
    return SplitIndices(train=train, val=val, test=test)


class FramePredictionDataset(Dataset):
    """Yields (past, targets) tensors.

    past: (K, 3, H, W). targets: (R, 3, H, W). Range [0,1]. R=rollout_steps.
    """

    def __init__(self, frames: np.ndarray, indices: np.ndarray, k: int = 5,
                 rollout_steps: int = 1, augment: bool = False):
        self.frames = frames
        self.indices = indices
        self.k = k
        self.rollout_steps = rollout_steps
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        t = int(self.indices[i])
        past = self.frames[t - self.k + 1 : t + 1]                        # (K, H, W, 3)
        targets = self.frames[t + 1 : t + 1 + self.rollout_steps]         # (R, H, W, 3)
        past_t = torch.from_numpy(past).float().div_(255.0).permute(0, 3, 1, 2).contiguous()
        targets_t = torch.from_numpy(targets).float().div_(255.0).permute(0, 3, 1, 2).contiguous()
        if self.augment and torch.rand(1).item() < 0.5:
            past_t = torch.flip(past_t, dims=(-1,))
            targets_t = torch.flip(targets_t, dims=(-1,))
        return past_t, targets_t


def load_frames(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[-1] not in (1, 3):
        raise ValueError(f"unexpected frames array: shape={arr.shape} dtype={arr.dtype}")
    return arr
