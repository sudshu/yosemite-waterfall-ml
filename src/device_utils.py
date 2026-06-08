"""Device selection helper.

Resolves a user-supplied device string into a concrete torch.device,
with sensible auto-detection across CUDA (NVIDIA), MPS (Apple Silicon),
and CPU.

Usage:
    from device_utils import resolve_device
    device = resolve_device(args.device)   # args.device default = "auto"
"""
from __future__ import annotations

import torch


def resolve_device(name: str = "auto") -> torch.device:
    """Pick a torch.device.

    name:
      - "auto"           -> mps if available, else cuda if available, else cpu
      - "cuda" / "cuda:N"-> that CUDA device if available, else cpu
      - "mps"            -> Apple Silicon GPU if available, else cpu
      - "cpu"            -> cpu
    """
    n = (name or "auto").lower()

    if n == "cpu":
        return torch.device("cpu")

    if n in ("auto", "best"):
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    if n.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(n)
        print(f"[device] requested {n!r} but CUDA is not available; falling back to cpu")
        return torch.device("cpu")

    if n == "mps":
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return torch.device("mps")
        print("[device] requested 'mps' but it is not available; falling back to cpu")
        return torch.device("cpu")

    # Anything else: let torch try directly.
    return torch.device(n)


def is_mps(device: torch.device) -> bool:
    return device.type == "mps"
