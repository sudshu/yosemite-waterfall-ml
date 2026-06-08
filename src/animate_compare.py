"""Side-by-side animation: real vs ML rollout vs physics+DA rollout, with error maps.

Layout: [real | ML | physics+DA | ML err | physics+DA err]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import animation as mpl_animation

from baselines import rollout_physics_4dvar, rollout_physics_da
from data import load_frames, make_splits
from device_utils import resolve_device
from evaluate import predict_ml
from rollout_eval import build_model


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


def to_show(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[-1] == 1:
        return img[..., 0]
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path,
                    default=Path(__file__).parent / "cache" / "frames_waterfall_gray.npy")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--R", type=int, default=90)
    ap.add_argument("--smooth-pairs", type=int, default=4,
                    help="number of past pairs averaged for the physics+DA velocity field")
    ap.add_argument("--physics", choices=["da", "4dvar"], default="4dvar",
                    help="which physics+DA baseline to render against ML")
    ap.add_argument("--err-vmax", type=float, default=60.0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    frames = load_frames(args.frames)
    cfg = json.loads((args.run_dir / "config.json").read_text())
    k = int(cfg["k"]); base = int(cfg["base"])
    splits = make_splits(len(frames), k, rollout_steps=args.R)
    if args.start is None:
        args.start = int(splits.test[0])
    if args.out is None:
        args.out = args.run_dir / f"compare_ml_vs_{args.physics}_start{args.start}_R{args.R}.mp4"

    device = resolve_device(args.device)
    model = build_model(cfg, channels=int(frames.shape[-1])).to(device)
    model.load_state_dict(
        torch.load(args.run_dir / "best.pt", map_location=device, weights_only=True)["model"])
    model.eval()

    t0 = args.start
    past = frames[t0 - k + 1 : t0 + 1]
    real = frames[t0 + 1 : t0 + 1 + args.R]
    ml = np.stack(rollout_ml(model, past, args.R, device), axis=0)
    if args.physics == "da":
        pda = np.stack(rollout_physics_da(past, args.R, smooth_pairs=args.smooth_pairs), axis=0)
        physics_label = "physics + DA (avg-flow)"
    else:
        pda = np.stack(rollout_physics_4dvar(past, args.R, time_evolve=False, n_iter=250), axis=0)
        physics_label = "physics + 4D-Var"
    print(f"start={args.start}  R={args.R}  channels={frames.shape[-1]}  physics={args.physics}")

    err_ml = np.abs(real.astype(np.float32) - ml.astype(np.float32)).mean(axis=(1, 2, 3))
    err_pda = np.abs(real.astype(np.float32) - pda.astype(np.float32)).mean(axis=(1, 2, 3))

    cmap = "gray" if frames.shape[-1] == 1 else None

    fig, axes = plt.subplots(1, 5, figsize=(13.5, 5.2),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.15, 1.15]})
    titles = ["real (truth)", "ML rollout", physics_label,
              "ML err (ML-real)", f"{physics_label} err"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    h_real = axes[0].imshow(to_show(real[0]), cmap=cmap, vmin=0, vmax=255)
    h_ml = axes[1].imshow(to_show(ml[0]), cmap=cmap, vmin=0, vmax=255)
    h_pda = axes[2].imshow(to_show(pda[0]), cmap=cmap, vmin=0, vmax=255)
    diff_ml0 = to_show(ml[0]).astype(np.float32) - to_show(real[0]).astype(np.float32)
    diff_pda0 = to_show(pda[0]).astype(np.float32) - to_show(real[0]).astype(np.float32)
    h_eml = axes[3].imshow(diff_ml0, cmap="RdBu_r", vmin=-args.err_vmax, vmax=args.err_vmax)
    h_epda = axes[4].imshow(diff_pda0, cmap="RdBu_r", vmin=-args.err_vmax, vmax=args.err_vmax)
    cbar = fig.colorbar(h_epda, ax=axes[4], fraction=0.05, pad=0.02)
    cbar.set_label("(pred - real) gray levels", fontsize=8)
    suptitle = fig.suptitle("step 0", fontsize=11)
    fig.tight_layout()

    def update(i: int):
        h_real.set_data(to_show(real[i]))
        h_ml.set_data(to_show(ml[i]))
        h_pda.set_data(to_show(pda[i]))
        h_eml.set_data(to_show(ml[i]).astype(np.float32) - to_show(real[i]).astype(np.float32))
        h_epda.set_data(to_show(pda[i]).astype(np.float32) - to_show(real[i]).astype(np.float32))
        suptitle.set_text(
            f"frame t0+{i+1}  ({(i+1)/args.fps:.2f} s)   "
            f"L1: ML={err_ml[i]:.2f}   {physics_label}={err_pda[i]:.2f}"
        )
        return [h_real, h_ml, h_pda, h_eml, h_epda, suptitle]

    anim = mpl_animation.FuncAnimation(fig, update, frames=args.R, interval=1000 / args.fps, blit=False)
    writer = mpl_animation.FFMpegWriter(fps=args.fps, codec="libx264", bitrate=2400)
    anim.save(args.out, writer=writer, dpi=140)
    plt.close(fig)
    print(f"wrote {args.out}  ({args.out.stat().st_size/1e6:.1f} MB)")
    print(f"final L1: ML={err_ml[-1]:.2f}   physics+DA={err_pda[-1]:.2f}   "
          f"mean L1: ML={err_ml.mean():.2f}   physics+DA={err_pda.mean():.2f}")


if __name__ == "__main__":
    main()
