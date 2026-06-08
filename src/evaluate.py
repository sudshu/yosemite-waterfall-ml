"""Evaluate ML model and classical baselines on the test slice.

Two modes:
  - default: compare full reconstructed next frame.
  - --delta: compare the predicted *change* (frame_{t+1} - last). Persistence
    is the trivial zero predictor in this regime and is excluded.

Outputs:
  metrics_test.json, metrics_bar.png, panel_examples.png, error_maps.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_fn

from baselines import predict_farneback, predict_linear, predict_persistence
from data import load_frames, make_splits
from device_utils import resolve_device
from model import ResidualFrameUNet


def psnr_uint8(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> float:
    diff = (pred.astype(np.float32) - target.astype(np.float32)) ** 2
    if mask is not None:
        diff = diff[mask]
    mse = float(np.mean(diff))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * np.log10(255.0 ** 2 / mse)


def ssim_uint8(pred: np.ndarray, target: np.ndarray) -> float:
    return float(ssim_fn(pred, target, channel_axis=-1, data_range=255))


def l1_uint8(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> float:
    diff = np.abs(pred.astype(np.float32) - target.astype(np.float32))
    if mask is not None:
        diff = diff[mask]
    return float(np.mean(diff))


@torch.no_grad()
def predict_ml(model: torch.nn.Module, past_uint8: np.ndarray, device: torch.device) -> np.ndarray:
    # past_uint8: (K, H, W, 3)
    x = torch.from_numpy(past_uint8).float().div_(255.0).permute(0, 3, 1, 2).unsqueeze(0).to(device)
    out = model(x).squeeze(0).permute(1, 2, 0).cpu().numpy()
    if model.predict_delta:
        last = past_uint8[-1].astype(np.float32) / 255.0
        recon = np.clip(last + out, 0.0, 1.0)
        return (recon * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    return (np.clip(out, 0, 1) * 255.0 + 0.5).clip(0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, default=Path(__file__).parent / "cache" / "frames_192x320.npy")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--device", default="auto",
                    help="'auto' picks mps > cuda > cpu; or pass 'cuda', 'mps', 'cpu'.")
    ap.add_argument("--delta", action="store_true",
                    help="Evaluate on the delta (frame_{t+1}-last) signal; drop persistence baseline.")
    args = ap.parse_args()

    frames = load_frames(args.frames)
    cfg = json.loads((args.run_dir / "config.json").read_text())
    k = int(cfg["k"])
    base = int(cfg["base"])
    predict_delta_model = bool(cfg.get("predict_delta", False))
    splits = make_splits(len(frames), k)

    device = resolve_device(args.device)
    model = ResidualFrameUNet(k=k, base=base, predict_delta=predict_delta_model).to(device)
    ckpt = torch.load(args.run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded model  k={k} base={base} predict_delta={predict_delta_model}  delta_mode_eval={args.delta}")

    methods = ["linear", "farneback", "ml"] if args.delta else ["persistence", "linear", "farneback", "ml"]
    colors = {"persistence": "#888888", "linear": "#1f77b4",
              "farneback": "#2ca02c", "ml": "#d62728"}

    metrics: dict[str, list[dict]] = {m: [] for m in methods}
    qual_idxs = np.linspace(0, len(splits.test) - 1, 4, dtype=int)
    qual_examples: dict[int, dict[str, np.ndarray]] = {}
    qual_deltas: dict[int, dict[str, np.ndarray]] = {}

    for i, t in enumerate(splits.test):
        past = frames[t - k + 1 : t + 1]              # (K, H, W, 3) uint8
        target = frames[t + 1]                         # (H, W, 3) uint8
        last = past[-1]
        all_preds = {
            "persistence": predict_persistence(past),
            "linear": predict_linear(past),
            "farneback": predict_farneback(past),
            "ml": predict_ml(model, past, device),
        }
        preds = {m: all_preds[m] for m in methods}
        true_delta = target.astype(np.float32) - last.astype(np.float32)  # (H,W,3) in -255..255
        for name, pred in preds.items():
            pred_delta = pred.astype(np.float32) - last.astype(np.float32)
            row = {
                "t_target": int(t + 1),
                "psnr": psnr_uint8(pred, target),
                "ssim": ssim_uint8(pred, target),
                "l1": l1_uint8(pred, target),
                "l1_delta": float(np.mean(np.abs(pred_delta - true_delta))),
                "rmse_delta": float(np.sqrt(np.mean((pred_delta - true_delta) ** 2))),
            }
            # Pearson r between flattened deltas (per memory: use 'r' not 'corr')
            a = pred_delta.ravel(); b = true_delta.ravel()
            if a.std() > 1e-6 and b.std() > 1e-6:
                row["r_delta"] = float(np.corrcoef(a, b)[0, 1])
            else:
                row["r_delta"] = 0.0
            metrics[name].append(row)
        if i in qual_idxs:
            qual_examples[int(t + 1)] = {"target": target, **preds}
            qual_deltas[int(t + 1)] = {
                "true": true_delta,
                **{name: preds[name].astype(np.float32) - last.astype(np.float32) for name in methods},
            }

    summary = {}
    for name in methods:
        arr = metrics[name]
        summary[name] = {
            "psnr_mean": float(np.mean([r["psnr"] for r in arr])),
            "psnr_std": float(np.std([r["psnr"] for r in arr])),
            "ssim_mean": float(np.mean([r["ssim"] for r in arr])),
            "ssim_std": float(np.std([r["ssim"] for r in arr])),
            "l1_mean": float(np.mean([r["l1"] for r in arr])),
            "l1_std": float(np.std([r["l1"] for r in arr])),
            "l1_delta_mean": float(np.mean([r["l1_delta"] for r in arr])),
            "rmse_delta_mean": float(np.mean([r["rmse_delta"] for r in arr])),
            "r_delta_mean": float(np.mean([r["r_delta"] for r in arr])),
            "n": len(arr),
        }
    # Naive zero-delta reference (i.e. persistence): true_delta L1 magnitude
    naive_l1 = float(np.mean([np.abs(
        frames[t + 1].astype(np.float32) - frames[t].astype(np.float32)
    ).mean() for t in splits.test]))
    out = {"summary": summary, "n_test": len(splits.test), "k": k,
           "delta_mode": args.delta, "naive_zero_delta_l1": naive_l1,
           "frames_path": str(args.frames), "frames_shape": list(frames.shape)}
    (args.run_dir / "metrics_test.json").write_text(json.dumps(out, indent=2))

    print(f"\nnaive zero-delta L1 (mean motion magnitude over test): {naive_l1:.3f} (0-255)")
    print("\n=== reconstruction metrics (full next-frame) ===")
    print(f"{'method':<12} {'PSNR (dB)':<14} {'SSIM':<14} {'L1':<8}")
    for name in methods:
        s = summary[name]
        print(f"{name:<12} {s['psnr_mean']:.2f} ± {s['psnr_std']:.2f}  "
              f"{s['ssim_mean']:.4f} ± {s['ssim_std']:.4f}  {s['l1_mean']:.3f}")
    print("\n=== motion (delta) metrics ===")
    print(f"{'method':<12} {'L1_delta':<10} {'RMSE_delta':<11} {'r':<6}")
    for name in methods:
        s = summary[name]
        print(f"{name:<12} {s['l1_delta_mean']:.3f}      {s['rmse_delta_mean']:.3f}       {s['r_delta_mean']:.3f}")

    # --- bar chart on delta metrics ---
    if args.delta:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
        titles = ["L1 of delta (lower better)", "RMSE of delta (lower better)", "r (motion correlation, higher better)"]
        keys = ["l1_delta_mean", "rmse_delta_mean", "r_delta_mean"]
        for ax, title, key in zip(axes, titles, keys):
            vals = [summary[m][key] for m in methods]
            bars = ax.bar(methods, vals, color=[colors[m] for m in methods])
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=15)
            if key == "l1_delta_mean":
                ax.axhline(naive_l1, color="black", lw=1, ls="--", label=f"naive zero-delta = {naive_l1:.2f}")
                ax.legend(fontsize=8)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        fig.suptitle("Motion (delta) prediction on waterfall crop -- test slice")
        fig.tight_layout()
        fig.savefig(args.run_dir / "metrics_bar.png", dpi=140)
        plt.close(fig)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
        titles = ["PSNR (dB) -- higher better", "SSIM -- higher better", "L1 -- lower better"]
        keys = ["psnr_mean", "ssim_mean", "l1_mean"]
        err_keys = ["psnr_std", "ssim_std", "l1_std"]
        for ax, title, key, ekey in zip(axes, titles, keys, err_keys):
            vals = [summary[m][key] for m in methods]
            errs = [summary[m][ekey] for m in methods]
            bars = ax.bar(methods, vals, yerr=errs, color=[colors[m] for m in methods], capsize=3)
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=15)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{v:.2f}" if key == "psnr_mean" else f"{v:.3f}",
                        ha="center", va="bottom", fontsize=9)
        fig.suptitle("Next-frame prediction on Yosemite waterfall (test slice)")
        fig.tight_layout()
        fig.savefig(args.run_dir / "metrics_bar.png", dpi=140)
        plt.close(fig)

    # --- qualitative reconstruction panel ---
    nrow = len(qual_examples)
    cols = ["target"] + methods
    fig, axes = plt.subplots(nrow, len(cols), figsize=(1.8 * len(cols), 2.6 * nrow))
    if nrow == 1:
        axes = axes[None, :]
    for r, (t_idx, panels) in enumerate(sorted(qual_examples.items())):
        for c, key in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(panels[key])
            if r == 0:
                ax.set_title(key)
            if c == 0:
                ax.set_ylabel(f"t={t_idx}")
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Qualitative reconstructions on test slice")
    fig.tight_layout()
    fig.savefig(args.run_dir / "panel_examples.png", dpi=140)
    plt.close(fig)

    # --- delta visualizations: true vs each method (RdBu_r divergent, per memory) ---
    if args.delta:
        nrow = len(qual_deltas)
        cols = ["true"] + methods
        fig, axes = plt.subplots(nrow, len(cols), figsize=(1.8 * len(cols), 2.6 * nrow))
        if nrow == 1:
            axes = axes[None, :]
        for r, (t_idx, panels) in enumerate(sorted(qual_deltas.items())):
            vmax = float(np.max(np.abs(panels["true"])))
            for c, key in enumerate(cols):
                ax = axes[r, c]
                im = ax.imshow(panels[key].mean(-1), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                if r == 0:
                    ax.set_title(f"delta {key}")
                if c == 0:
                    ax.set_ylabel(f"t={t_idx}")
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle("Predicted motion (frame_t+1 - frame_t), divergent scale")
        fig.tight_layout()
        fig.savefig(args.run_dir / "delta_panel.png", dpi=140)
        plt.close(fig)

    # --- error maps for ML vs Farneback (delta error) on a representative test frame ---
    t_pick = sorted(qual_examples.keys())[len(qual_examples) // 2]
    target = qual_examples[t_pick]["target"].astype(np.float32) / 255.0
    last = frames[t_pick - 1].astype(np.float32) / 255.0
    true_delta = target - last
    fb_pred_delta = qual_examples[t_pick]["farneback"].astype(np.float32) / 255.0 - last
    ml_pred_delta = qual_examples[t_pick]["ml"].astype(np.float32) / 255.0 - last
    fb_err = fb_pred_delta - true_delta
    ml_err = ml_pred_delta - true_delta
    vmax = float(max(np.abs(fb_err).max(), np.abs(ml_err).max()))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    axes[0].imshow(qual_examples[t_pick]["target"]); axes[0].set_title("ground truth"); axes[0].axis("off")
    im1 = axes[1].imshow(fb_err.mean(-1), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[1].set_title("Farneback delta err (pred-true)"); axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    im2 = axes[2].imshow(ml_err.mean(-1), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[2].set_title("ML delta err (pred-true)"); axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)
    fig.suptitle(f"Per-pixel motion error on test frame t={t_pick}")
    fig.tight_layout()
    fig.savefig(args.run_dir / "error_maps.png", dpi=140)
    plt.close(fig)

    print(f"\nwrote {args.run_dir}/metrics_test.json")
    print(f"wrote {args.run_dir}/metrics_bar.png")
    print(f"wrote {args.run_dir}/panel_examples.png")
    if args.delta:
        print(f"wrote {args.run_dir}/delta_panel.png")
    print(f"wrote {args.run_dir}/error_maps.png")


if __name__ == "__main__":
    main()
