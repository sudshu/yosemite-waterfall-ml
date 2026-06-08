"""Aggressive contrast stretching on the stabilised grayscale cache.

For each pixel: f_new(x,y,t) = clip((f(x,y,t) - mu(x,y)) * gain + 128, 0, 255)
where gain = 128 / sigma_target, mu and sigma are per-pixel temporal stats on the
training portion, and sigma_target is the 90th-percentile sigma.

Effect:
  - Static rocks (sigma ~ 1-3): deviations are tiny, gain * deviation stays near
    zero, output stays near 128 (uniform mid-gray).
  - Waterfall (sigma > sigma_target): deviations get amplified beyond +/-128 and
    *saturate* to the full 0-255 range, occupying the entire colour scale.
This is the user's "make the waterfall use the full color scale" request.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CACHE = Path(__file__).parent / "cache"


def main() -> None:
    src = CACHE / "frames_waterfall_stab_gray.npy"
    dst = CACHE / "frames_waterfall_stab_renorm_gray.npy"
    arr = np.load(src)                                # (T, H, W, 1) uint8
    T, H, W, C = arr.shape
    print(f"loaded {src}  {arr.shape}")

    train_n = int(0.6 * T)
    arr_f = arr.astype(np.float32)
    mu = arr_f[:train_n].mean(axis=0)                   # (H, W, C)
    sigma = arr_f[:train_n].std(axis=0)                 # (H, W, C)
    sigma_target = float(np.quantile(sigma, 0.90))
    gain = 128.0 / max(sigma_target, 1e-6)
    print(f"sigma summary: mean={sigma.mean():.2f} max={sigma.max():.2f} q90={sigma_target:.2f}")
    print(f"gain = {gain:.2f}  (each sigma_target unit of deviation -> 128 gray-levels)")

    renorm_f = (arr_f - mu) * gain + 128.0
    renorm = np.clip(renorm_f, 0, 255).astype(np.uint8)
    sat_lo = float((renorm_f < 0).mean())
    sat_hi = float((renorm_f > 255).mean())
    print(f"saturation: clipped low {sat_lo:.3f} of pixels, clipped high {sat_hi:.3f}")
    weight = np.zeros_like(sigma)  # placeholder for diagnostic plot below
    np.save(dst, renorm)
    print(f"wrote {dst}  shape={renorm.shape}  ({dst.stat().st_size/1e6:.1f} MB)")

    # diagnostic: side-by-side mid-frame, weight, sigma
    mid = T // 2
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    axes[0, 0].imshow(arr[mid, ..., 0], cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("orig stabilised frame"); axes[0, 0].axis("off")
    axes[0, 1].imshow(renorm[mid, ..., 0], cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("renormalised frame"); axes[0, 1].axis("off")
    diff = renorm[mid, ..., 0].astype(np.float32) - arr[mid, ..., 0].astype(np.float32)
    vmax = float(np.abs(diff).max())
    im = axes[0, 2].imshow(diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[0, 2].set_title("diff (renorm-orig)"); axes[0, 2].axis("off")
    plt.colorbar(im, ax=axes[0, 2], fraction=0.046)
    axes[1, 0].imshow(mu[..., 0], cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("per-pixel temporal mean (training)"); axes[1, 0].axis("off")
    im_s = axes[1, 1].imshow(sigma[..., 0], cmap="magma")
    axes[1, 1].set_title(f"per-pixel temporal sigma (q90={sigma_target:.1f})"); axes[1, 1].axis("off")
    plt.colorbar(im_s, ax=axes[1, 1], fraction=0.046)
    # show histogram of original vs renormalised pixel intensities
    axes[1, 2].hist(arr[mid].ravel(), bins=64, alpha=0.5, label="orig", color="gray")
    axes[1, 2].hist(renorm[mid].ravel(), bins=64, alpha=0.5, label="renorm", color="C1")
    axes[1, 2].set_xlim(0, 255); axes[1, 2].legend(); axes[1, 2].set_title("intensity histogram")
    axes[1, 2].set_xlabel("gray value")
    fig.tight_layout()
    fig.savefig(CACHE / "renorm_check.png", dpi=140)
    plt.close(fig)
    print(f"wrote {CACHE/'renorm_check.png'}")


if __name__ == "__main__":
    main()
