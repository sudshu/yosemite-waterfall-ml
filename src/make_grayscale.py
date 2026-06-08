"""Convert RGB waterfall cache to single-channel grayscale (Rec. 601 luminance)."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

CACHE = Path(__file__).parent / "cache"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-name", type=str, default="frames_waterfall.npy",
                    help="input RGB cache file in cache/")
    ap.add_argument("--out-name", type=str, default="frames_waterfall_gray.npy",
                    help="output grayscale cache file in cache/")
    args = ap.parse_args()

    src = CACHE / args.src_name
    dst = CACHE / args.out_name
    arr = np.load(src)  # (T, H, W, 3) uint8
    print(f"loaded {src} shape={arr.shape}")
    out = np.empty(arr.shape[:3] + (1,), dtype=np.uint8)
    for i in range(arr.shape[0]):
        out[i, ..., 0] = cv2.cvtColor(arr[i], cv2.COLOR_RGB2GRAY)
    np.save(dst, out)
    print(f"wrote {dst} shape={out.shape}  ({dst.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
