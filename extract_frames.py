"""Decode the waterfall MOV into a single .npy frame cache.

Output: frames_uint8 of shape (T, H, W, 3) at 192x320 (HxW portrait).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

DEFAULT_VIDEO = Path(
    "/mnt/data3/pandeysu/ML_traning/compoformer/transfer_from_tacc/wrf_ml_transfer_arcade_clean/transfer_data/yosemite_bridal.MOV"
)


def decode_video(path: Path, out_h: int, out_w: int) -> np.ndarray:
    """Decode video to uint8 array (T, H, W, 3) via ffmpeg pipe."""
    cmd = [
        "ffmpeg",
        "-loglevel", "error",
        "-i", str(path),
        "-vf", f"scale={out_w}:{out_h}",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    frame_bytes = out_h * out_w * 3
    n = len(proc.stdout) // frame_bytes
    if n * frame_bytes != len(proc.stdout):
        print(f"warning: trailing {len(proc.stdout) - n * frame_bytes} bytes ignored", file=sys.stderr)
    arr = np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8)
    return arr.reshape(n, out_h, out_w, 3).copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "cache" / "frames_192x320.npy")
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--width", type=int, default=192)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"decoding {args.video} -> {args.height}x{args.width}")
    frames = decode_video(args.video, args.height, args.width)
    print(f"  shape={frames.shape} dtype={frames.dtype} min={frames.min()} max={frames.max()}")
    np.save(args.out, frames)
    size_mb = args.out.stat().st_size / 1e6
    print(f"wrote {args.out}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
