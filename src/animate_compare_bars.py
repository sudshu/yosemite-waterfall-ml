"""Side-by-side animation real vs ML vs 4D-Var + an error-evolution bar plot.

Top row: real | ML | 4D-Var | ML err | 4D-Var err
Bottom row: grouped bar plot of per-step L1 error (ML in red, 4D-Var in brown),
            with the bar at the current rollout step outlined in black.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import animation as mpl_animation
from matplotlib import gridspec

from baselines import rollout_physics_4dvar, rollout_physics_4dvar_longwindow
from data import load_frames, make_splits
from device_utils import resolve_device
from evaluate import predict_ml
from rollout_eval import build_model


@torch.no_grad()
def rollout_ml(model, past, R, device):
    mk = int(getattr(model, "k", past.shape[0]))
    rolling = past[-mk:].copy()
    out = []
    for _ in range(R):
        pred = predict_ml(model, rolling, device)
        out.append(pred)
        rolling = np.concatenate([rolling[1:], pred[None]], axis=0)
    return out


def to_show(img):
    return img[..., 0] if (img.ndim == 3 and img.shape[-1] == 1) else img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path,
                    default=Path(__file__).parent / "cache" / "frames_waterfall_stab_gray.npy")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--R", type=int, default=60)
    ap.add_argument("--err-vmax", type=float, default=60.0)
    ap.add_argument("--physics", choices=["4dvar", "4dvar_lw15"], default="4dvar")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--dpi", type=int, default=120)
    ap.add_argument("--figw", type=float, default=14.0)
    ap.add_argument("--figh", type=float, default=8.0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    frames = load_frames(args.frames)
    cfg = json.loads((args.run_dir / "config.json").read_text())
    k = int(cfg["k"]); base = int(cfg["base"])
    splits = make_splits(len(frames), k, rollout_steps=args.R)
    if args.start is None:
        args.start = int(splits.test[0])
    if args.out is None:
        args.out = args.run_dir / f"compare_with_bars_start{args.start}_R{args.R}.mp4"

    device = resolve_device(args.device)
    model = build_model(cfg, channels=int(frames.shape[-1])).to(device)
    model.load_state_dict(
        torch.load(args.run_dir / "best.pt", map_location=device, weights_only=True)["model"])
    model.eval()

    t0 = args.start
    past = frames[t0 - k + 1 : t0 + 1]
    past_lw = frames[max(0, t0 - 14): t0 + 1]
    real = frames[t0 + 1 : t0 + 1 + args.R]
    ml = np.stack(rollout_ml(model, past, args.R, device), axis=0)
    if args.physics == "4dvar":
        phys = np.stack(rollout_physics_4dvar(past, args.R, time_evolve=False, n_iter=250), axis=0)
        phys_label = "physics + 4D-Var"
    else:
        phys = np.stack(rollout_physics_4dvar_longwindow(past_lw, args.R, n_iter=500), axis=0)
        phys_label = "physics + 4D-Var lw15"

    err_ml = np.abs(real.astype(np.float32) - ml.astype(np.float32)).mean(axis=(1, 2, 3))
    err_phys = np.abs(real.astype(np.float32) - phys.astype(np.float32)).mean(axis=(1, 2, 3))
    print(f"start={t0}  R={args.R}  channels={frames.shape[-1]}  physics={args.physics}")

    cmap = "gray" if frames.shape[-1] == 1 else None
    H, W = real.shape[1:3]

    fig = plt.figure(figsize=(args.figw, args.figh))
    gs = gridspec.GridSpec(2, 5, height_ratios=[2.5, 1], hspace=0.32, wspace=0.18)
    ax_real = fig.add_subplot(gs[0, 0])
    ax_ml = fig.add_subplot(gs[0, 1])
    ax_ph = fig.add_subplot(gs[0, 2])
    ax_eml = fig.add_subplot(gs[0, 3])
    ax_eph = fig.add_subplot(gs[0, 4])
    ax_bar = fig.add_subplot(gs[1, :])

    for ax, title in zip([ax_real, ax_ml, ax_ph, ax_eml, ax_eph],
                          ["real (truth)", "ML rollout", phys_label,
                           "ML err (ML-real)", f"{phys_label} err"]):
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    h_real = ax_real.imshow(to_show(real[0]), cmap=cmap, vmin=0, vmax=255)
    h_ml = ax_ml.imshow(to_show(ml[0]), cmap=cmap, vmin=0, vmax=255)
    h_ph = ax_ph.imshow(to_show(phys[0]), cmap=cmap, vmin=0, vmax=255)
    diff_ml0 = to_show(ml[0]).astype(np.float32) - to_show(real[0]).astype(np.float32)
    diff_ph0 = to_show(phys[0]).astype(np.float32) - to_show(real[0]).astype(np.float32)
    h_eml = ax_eml.imshow(diff_ml0, cmap="RdBu_r", vmin=-args.err_vmax, vmax=args.err_vmax)
    h_eph = ax_eph.imshow(diff_ph0, cmap="RdBu_r", vmin=-args.err_vmax, vmax=args.err_vmax)
    fig.colorbar(h_eph, ax=ax_eph, fraction=0.05, pad=0.03, label="(pred-real) gray levels")

    # Bar plot of per-step L1 error
    steps = np.arange(1, args.R + 1)
    bw = 0.4
    bars_ml = ax_bar.bar(steps - bw / 2, err_ml, width=bw, color="#d62728", label="ML")
    bars_ph = ax_bar.bar(steps + bw / 2, err_phys, width=bw, color="#8c564b", label=phys_label)
    ax_bar.set_xlabel("rollout step (frames)")
    ax_bar.set_ylabel("frame L1 error (0-255)")
    ax_bar.set_xlim(0.3, args.R + 0.7)
    ax_bar.set_ylim(0, 1.1 * max(err_ml.max(), err_phys.max()))
    ax_bar.grid(alpha=0.3, axis="y")
    ax_bar.legend(loc="upper left", fontsize=10)
    # secondary x-axis in seconds (top)
    sec = ax_bar.secondary_xaxis("top", functions=(lambda s: s / args.fps, lambda x: x * args.fps))
    sec.set_xlabel("seconds")
    # Highlight bars for current step
    highlight_ml = ax_bar.bar(steps - bw / 2, 0 * err_ml, width=bw,
                                edgecolor="black", linewidth=0, facecolor="none")
    highlight_ph = ax_bar.bar(steps + bw / 2, 0 * err_phys, width=bw,
                                edgecolor="black", linewidth=0, facecolor="none")

    suptitle = fig.suptitle("step 0", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    def update(i):
        h_real.set_data(to_show(real[i]))
        h_ml.set_data(to_show(ml[i]))
        h_ph.set_data(to_show(phys[i]))
        h_eml.set_data(to_show(ml[i]).astype(np.float32) - to_show(real[i]).astype(np.float32))
        h_eph.set_data(to_show(phys[i]).astype(np.float32) - to_show(real[i]).astype(np.float32))
        suptitle.set_text(
            f"frame t0+{i+1}  ({(i+1)/args.fps:.2f} s)   "
            f"L1: ML={err_ml[i]:.2f}   {phys_label}={err_phys[i]:.2f}"
        )
        # Update current-step highlighting on bars
        for j, (bml, bph) in enumerate(zip(highlight_ml, highlight_ph)):
            if j == i:
                bml.set_edgecolor("black"); bml.set_linewidth(1.6)
                bml.set_height(err_ml[j])
                bph.set_edgecolor("black"); bph.set_linewidth(1.6)
                bph.set_height(err_phys[j])
            else:
                bml.set_linewidth(0); bml.set_height(0)
                bph.set_linewidth(0); bph.set_height(0)
        return ([h_real, h_ml, h_ph, h_eml, h_eph, suptitle] +
                list(highlight_ml) + list(highlight_ph))

    anim = mpl_animation.FuncAnimation(fig, update, frames=args.R, interval=1000 / args.fps, blit=False)
    writer = mpl_animation.FFMpegWriter(fps=args.fps, codec="libx264", bitrate=2400)
    anim.save(args.out, writer=writer, dpi=args.dpi)
    plt.close(fig)
    print(f"wrote {args.out}  ({args.out.stat().st_size/1e6:.1f} MB)")
    print(f"mean L1: ML={err_ml.mean():.2f}   {phys_label}={err_phys.mean():.2f}")


if __name__ == "__main__":
    main()
