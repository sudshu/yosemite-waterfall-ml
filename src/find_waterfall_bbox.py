"""Locate the falling-water region from per-pixel temporal std on the training slice.

Writes:
  cache/frames_waterfall.npy   - cropped uint8 frames (T, h, w, 3)
  cache/bbox.json              - bbox metadata
  cache/bbox_overlay.png       - visualization of detected bbox on a sample frame
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

CACHE = Path(__file__).parent / "cache"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantile", type=float, default=0.90,
                    help="lower -> wider mask; 0.90 narrow column, 0.75 most of the waterfall")
    ap.add_argument("--closing", type=int, default=5,
                    help="morphological closing iterations to glue nearby high-std blobs")
    ap.add_argument("--src-name", type=str, default="frames_192x320.npy",
                    help="input cache file (e.g. frames_192x320_stab.npy after stabilization)")
    ap.add_argument("--out-name", type=str, default="frames_waterfall.npy")
    ap.add_argument("--overlay-name", type=str, default="bbox_overlay.png")
    ap.add_argument("--mode", choices=["largest_cc", "union"], default="largest_cc",
                    help="largest_cc: bbox of largest connected component; union: bbox of all above-threshold pixels")
    ap.add_argument("--manual", nargs=4, type=int, default=None, metavar=("Y0", "Y1", "X0", "X1"),
                    help="override auto-detection with explicit (y0 y1 x0 x1).")
    args = ap.parse_args()

    frames = np.load(CACHE / args.src_name)  # (T, H, W, 3) uint8
    T, H, W, _ = frames.shape
    train = frames[: int(0.6 * T)].astype(np.float32)
    pixel_std = train.std(axis=0).mean(-1)  # (H, W)

    # Threshold + morphological cleanup, then take the largest connected component.
    thr = np.quantile(pixel_std, args.quantile)
    motion = pixel_std >= thr
    motion = ndimage.binary_opening(motion, iterations=1)
    motion = ndimage.binary_closing(motion, iterations=args.closing)
    if args.manual is not None:
        y0, y1, x0, x1 = args.manual
        # round to multiples of 8
        y1 = y0 + ((y1 - y0) // 8) * 8
        x1 = x0 + ((x1 - x0) // 8) * 8
        h = y1 - y0
        w = x1 - x0
        print(f"manual bbox=(y={y0}:{y1}, x={x0}:{x1})  size={h}x{w}")
    else:
        if args.mode == "largest_cc":
            labels, n_comp = ndimage.label(motion)
            if n_comp == 0:
                raise RuntimeError("no motion region detected")
            sizes = ndimage.sum(motion, labels, index=range(1, n_comp + 1))
            largest = int(np.argmax(sizes)) + 1
            blob = labels == largest
            print(f"largest connected component: {int(sizes[largest-1])} px of {motion.sum()} total")
        else:
            blob = motion
            print(f"union of above-threshold pixels: {motion.sum()} px")
        ys, xs = np.where(blob)
        y0, y1 = int(ys.min()), int(ys.max() + 1)
        x0, x1 = int(xs.min()), int(xs.max() + 1)
        pad = 4
        y0 = max(0, y0 - pad); y1 = min(H, y1 + pad)
        x0 = max(0, x0 - pad); x1 = min(W, x1 + pad)
        h = ((y1 - y0) // 8) * 8
        w = ((x1 - x0) // 8) * 8
        y1 = y0 + h
        x1 = x0 + w
        print(f"motion threshold std={thr:.2f}  bbox=(y={y0}:{y1}, x={x0}:{x1})  size={h}x{w}")

    cropped = frames[:, y0:y1, x0:x1, :].copy()
    np.save(CACHE / args.out_name, cropped)
    print(f"wrote {args.out_name} shape={cropped.shape}")

    bbox = {"y0": y0, "y1": y1, "x0": x0, "x1": x1, "H": H, "W": W,
            "threshold_std": float(thr), "quantile": args.quantile, "closing": args.closing}
    (CACHE / "bbox.json").write_text(json.dumps(bbox, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    axes[0].imshow(frames[T // 2]); axes[0].set_title("sample frame"); axes[0].axis("off")
    im = axes[1].imshow(pixel_std, cmap="magma")
    axes[1].set_title("temporal std (training slice)"); axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    axes[2].imshow(frames[T // 2])
    rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=2)
    axes[2].add_patch(rect)
    axes[2].set_title(f"waterfall bbox {h}x{w}"); axes[2].axis("off")
    fig.tight_layout()
    fig.savefig(CACHE / args.overlay_name, dpi=140)
    plt.close(fig)
    print(f"wrote {args.overlay_name}")


if __name__ == "__main__":
    main()
