"""Encode a (T,H,W,1) or (T,H,W,3) uint8 frames cache into an MP4 via ffmpeg."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    arr = np.load(args.frames)
    if arr.dtype != np.uint8 or arr.ndim != 4:
        raise ValueError(f"unexpected shape/dtype: {arr.shape} {arr.dtype}")
    T, H, W, C = arr.shape
    if C == 1:
        # broadcast grayscale to 3 channels for video container compatibility
        arr3 = np.broadcast_to(arr, (T, H, W, 3)).copy()
    elif C == 3:
        arr3 = arr
    else:
        raise ValueError(f"unsupported channels {C}")

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(args.fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(args.out),
    ]
    proc = subprocess.run(cmd, input=arr3.tobytes(), check=True, capture_output=True)
    print(f"wrote {args.out}  ({args.out.stat().st_size/1e6:.1f} MB, {T} frames @ {args.fps} fps, {W}x{H})")


if __name__ == "__main__":
    main()
