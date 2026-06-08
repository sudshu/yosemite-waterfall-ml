"""Stabilize the waterfall clip with global translation.

Estimate per-frame (dx, dy) shift to a reference frame using phase correlation
on a static rocks/cliff patch. Apply the inverse shift to each full-resolution
frame. Output the stabilized cache + a diagnostic plot showing residual shake.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

CACHE = Path(__file__).parent / "cache"


def estimate_shifts(gray_frames: np.ndarray, patch_y, patch_x) -> np.ndarray:
    """Phase-correlate each frame's static patch against the reference (frame 0)."""
    T = gray_frames.shape[0]
    p_ref = gray_frames[0, patch_y[0]:patch_y[1], patch_x[0]:patch_x[1]].astype(np.float32)
    shifts = np.zeros((T, 2), dtype=np.float32)
    for i in range(1, T):
        p_i = gray_frames[i, patch_y[0]:patch_y[1], patch_x[0]:patch_x[1]].astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(p_ref, p_i)
        shifts[i] = (dx, dy)
    return shifts


def smooth_shifts(shifts: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Light Gaussian smoothing of the shift timeseries to suppress per-frame noise.

    sigma=1.5 keeps real low-frequency camera drift while suppressing single-frame
    phase-correlation noise.
    """
    if sigma <= 0:
        return shifts.copy()
    out = np.zeros_like(shifts)
    half = max(3, int(round(3 * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    for c in range(2):
        out[:, c] = np.convolve(shifts[:, c], kernel, mode="same")
    return out


def warp_translate(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Apply translation (dx, dy) to img using cv2.warpAffine.

    Convention: positive dx -> shift right; positive dy -> shift down.
    To stabilise, we apply the *inverse* of the measured shift.
    """
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    h, w = img.shape[:2]
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def main() -> None:
    frames = np.load(CACHE / "frames_192x320.npy")
    T, H, W, C = frames.shape
    print(f"loaded {frames.shape}")

    gray = np.empty((T, H, W), dtype=np.uint8)
    for i in range(T):
        gray[i] = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)

    patch_y = (0, 80)
    patch_x = (128, 192)
    print(f"static patch: y={patch_y}, x={patch_x}")

    raw_shifts = estimate_shifts(gray, patch_y, patch_x)
    smooth = smooth_shifts(raw_shifts, sigma=1.5)
    print(f"raw     shift |dx| max={np.abs(raw_shifts[:, 0]).max():.2f}, |dy| max={np.abs(raw_shifts[:, 1]).max():.2f}")
    print(f"smooth  shift |dx| max={np.abs(smooth[:, 0]).max():.2f},   |dy| max={np.abs(smooth[:, 1]).max():.2f}")

    # Stabilise: each frame is the source. Apply translation (-dx, -dy) to align to ref.
    out = np.empty_like(frames)
    out[0] = frames[0]
    for i in range(1, T):
        out[i] = warp_translate(frames[i], -smooth[i, 0], -smooth[i, 1])
    print(f"stabilised cache shape: {out.shape}")

    np.save(CACHE / "frames_192x320_stab.npy", out)
    np.save(CACHE / "stab_shifts.npy", smooth)
    print(f"wrote {CACHE/'frames_192x320_stab.npy'}")

    # Diagnostic: re-run static-patch std on stabilised frames.
    gray_stab = np.empty((T, H, W), dtype=np.uint8)
    for i in range(T):
        gray_stab[i] = cv2.cvtColor(out[i], cv2.COLOR_RGB2GRAY)
    patch_orig = gray[:, patch_y[0]:patch_y[1], patch_x[0]:patch_x[1]].astype(np.float32)
    patch_stab = gray_stab[:, patch_y[0]:patch_y[1], patch_x[0]:patch_x[1]].astype(np.float32)
    std_orig = patch_orig.std(axis=0)
    std_stab = patch_stab.std(axis=0)
    print(f"static-patch std mean: orig={std_orig.mean():.2f}  stab={std_stab.mean():.2f}")
    print(f"static-patch std max:  orig={std_orig.max():.2f}  stab={std_stab.max():.2f}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(raw_shifts[:, 0], lw=0.5, alpha=0.5, label="raw")
    axes[0, 0].plot(smooth[:, 0], lw=1.0, label="smoothed")
    axes[0, 0].set_title("dx (px) -- camera drift before stabilisation")
    axes[0, 0].legend(); axes[0, 0].grid(alpha=0.3); axes[0, 0].axhline(0, color="k", lw=0.5)
    axes[0, 1].plot(raw_shifts[:, 1], lw=0.5, alpha=0.5, label="raw")
    axes[0, 1].plot(smooth[:, 1], lw=1.0, label="smoothed")
    axes[0, 1].set_title("dy (px) -- camera drift before stabilisation")
    axes[0, 1].legend(); axes[0, 1].grid(alpha=0.3); axes[0, 1].axhline(0, color="k", lw=0.5)
    vmax = max(std_orig.max(), std_stab.max())
    im0 = axes[1, 0].imshow(std_orig, cmap="magma", vmin=0, vmax=vmax)
    axes[1, 0].set_title(f"static-patch std (orig)\nmean={std_orig.mean():.2f}")
    plt.colorbar(im0, ax=axes[1, 0], fraction=0.046)
    im1 = axes[1, 1].imshow(std_stab, cmap="magma", vmin=0, vmax=vmax)
    axes[1, 1].set_title(f"static-patch std (stabilised)\nmean={std_stab.mean():.2f}")
    plt.colorbar(im1, ax=axes[1, 1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(CACHE / "stabilization_check.png", dpi=140)
    plt.close(fig)
    print(f"wrote {CACHE/'stabilization_check.png'}")


if __name__ == "__main__":
    main()
