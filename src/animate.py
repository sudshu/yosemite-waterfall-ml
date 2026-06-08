"""Render a side-by-side animation: real waterfall vs ML autoregressive rollout.

Layout per frame: [real | ML rollout | persistence | abs error (real - ML)]
Saves an mp4 alongside an "error vs step" curve in the title.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import animation as mpl_animation

from data import load_frames, make_splits
from device_utils import resolve_device
from evaluate import predict_ml
from model import ResidualFrameUNet


@torch.no_grad()
def rollout_ml(model: torch.nn.Module, past: np.ndarray, R: int,
               device: torch.device) -> list[np.ndarray]:
    rolling = past.copy()
    out = []
    for _ in range(R):
        pred = predict_ml(model, rolling, device)
        out.append(pred)
        rolling = np.concatenate([rolling[1:], pred[None]], axis=0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path,
                    default=Path(__file__).parent / "cache" / "frames_waterfall_gray.npy")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--start", type=int, default=None,
                    help="Start frame index in the test slice. Default = first valid test start.")
    ap.add_argument("--R", type=int, default=90, help="Number of rollout steps to animate (default 90 = 3 s).")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    frames = load_frames(args.frames)                     # (T, H, W, 1) or (T, H, W, 3) uint8
    cfg = json.loads((args.run_dir / "config.json").read_text())
    k = int(cfg["k"]); base = int(cfg["base"])
    splits = make_splits(len(frames), k, rollout_steps=args.R)

    if args.start is None:
        args.start = int(splits.test[0])
    if args.out is None:
        args.out = args.run_dir / f"animation_start{args.start}_R{args.R}.mp4"

    device = resolve_device(args.device)
    model = ResidualFrameUNet(
        k=k, base=base, predict_delta=True,
        temporal_context=bool(cfg.get("temporal_context", False)),
        channels=int(frames.shape[-1])).to(device)
    model.load_state_dict(
        torch.load(args.run_dir / "best.pt", map_location=device, weights_only=True)["model"])
    model.eval()
    print(f"loaded {args.run_dir/'best.pt'}  channels={frames.shape[-1]}  start={args.start}  R={args.R}")

    t0 = args.start
    past = frames[t0 - k + 1 : t0 + 1]
    real = frames[t0 + 1 : t0 + 1 + args.R]                        # (R, H, W, C)
    ml_preds = np.stack(rollout_ml(model, past, args.R, device), axis=0)  # (R, H, W, C)
    persistence = np.broadcast_to(past[-1], real.shape).copy()

    # per-step L1 error (full frame, 0-255)
    err_ml = np.abs(real.astype(np.float32) - ml_preds.astype(np.float32)).mean(axis=(1, 2, 3))
    err_per = np.abs(real.astype(np.float32) - persistence.astype(np.float32)).mean(axis=(1, 2, 3))

    # render with matplotlib
    H, W, C = real.shape[1:]

    def to_show(img: np.ndarray) -> np.ndarray:
        if C == 1:
            return img[..., 0]
        return img

    cmap = "gray" if C == 1 else None

    fig, axes = plt.subplots(1, 4, figsize=(11, 5),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    titles = ["real (truth)", "ML rollout", "persistence", "ML err |real-ML|"]
    img_handles = []
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    h0 = axes[0].imshow(to_show(real[0]), cmap=cmap, vmin=0, vmax=255)
    h1 = axes[1].imshow(to_show(ml_preds[0]), cmap=cmap, vmin=0, vmax=255)
    h2 = axes[2].imshow(to_show(persistence[0]), cmap=cmap, vmin=0, vmax=255)
    diff0 = (to_show(ml_preds[0]).astype(np.float32) - to_show(real[0]).astype(np.float32))
    err_vmax = 60.0
    h3 = axes[3].imshow(diff0, cmap="RdBu_r", vmin=-err_vmax, vmax=err_vmax)
    cbar = fig.colorbar(h3, ax=axes[3], fraction=0.05, pad=0.02)
    cbar.set_label("ML - real (gray levels)", fontsize=8)
    img_handles = [h0, h1, h2, h3]
    suptitle = fig.suptitle("step 0 / 0", fontsize=11)
    fig.tight_layout()

    def update(i: int):
        h0.set_data(to_show(real[i]))
        h1.set_data(to_show(ml_preds[i]))
        h2.set_data(to_show(persistence[i]))
        diff = (to_show(ml_preds[i]).astype(np.float32) - to_show(real[i]).astype(np.float32))
        h3.set_data(diff)
        suptitle.set_text(
            f"frame t0+{i+1}  ({(i+1)/args.fps:.2f} s)   "
            f"L1 ML={err_ml[i]:.2f}   persistence={err_per[i]:.2f}"
        )
        return img_handles + [suptitle]

    anim = mpl_animation.FuncAnimation(fig, update, frames=args.R, interval=1000 / args.fps, blit=False)
    writer = mpl_animation.FFMpegWriter(fps=args.fps, codec="libx264", bitrate=2400)
    anim.save(args.out, writer=writer, dpi=140)
    plt.close(fig)
    print(f"wrote {args.out}  ({args.out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
