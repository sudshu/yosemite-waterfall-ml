"""Autoregressive rollout evaluation: error growth vs lead time.

For each starting frame t in the test slice, run R_eval rollout steps for each
method (ML, ML_singlestep, persistence, linear, Farneback) and record the
per-step frame-level error (L1 in 0-255). Plot mean error vs step.

Method protocols at rollout step k (window has K-1 history + 1 latest):
  persistence: always predict the same anchor frame -> window never updates.
  linear: window of last 2 frames, extrapolate; append prediction.
  farneback: estimate flow on last 2 frames in window, warp last forward; append.
  ml: K-frame window, predict delta, append last+delta.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from baselines import (predict_farneback, predict_linear, predict_persistence,
                       rollout_physics_4dvar, rollout_physics_4dvar_longwindow,
                       rollout_physics_da)
from data import load_frames, make_splits
from device_utils import resolve_device
from evaluate import predict_ml
from model import ResidualFrameUNet
from model_swin import SwinUNet
from model_vit import ViTUNet
from model_fno import FNOUNet


def build_model(cfg: dict, channels: int) -> torch.nn.Module:
    """Instantiate model from a saved config.json (handles UNet / Swin)."""
    model_type = cfg.get("model", cfg.get("model_type", "unet"))
    kwargs = dict(
        k=int(cfg["k"]), base=int(cfg["base"]),
        predict_delta=bool(cfg.get("predict_delta", True)),
        temporal_context=bool(cfg.get("temporal_context", False)),
        channels=channels,
    )
    if model_type == "swin":
        kwargs["temporal_attention"] = bool(cfg.get("temporal_attention", False))
        kwargs["probabilistic"] = bool(cfg.get("probabilistic", False))
        return SwinUNet(**kwargs)
    if model_type == "vit":
        return ViTUNet(**kwargs)
    if model_type == "fno":
        return FNOUNet(**kwargs)
    return ResidualFrameUNet(**kwargs)


def rollout_persistence(past: np.ndarray, R: int) -> list[np.ndarray]:
    out = []
    anchor = past[-1].copy()
    for _ in range(R):
        out.append(anchor.copy())
    return out


def rollout_linear(past: np.ndarray, R: int) -> list[np.ndarray]:
    window = list(past[-2:].copy())  # uint8
    out = []
    for _ in range(R):
        prev, last = window[-2], window[-1]
        pred = np.clip(2.0 * last.astype(np.float32) - prev.astype(np.float32), 0, 255).astype(np.uint8)
        out.append(pred)
        window = [last, pred]
    return out


def rollout_farneback(past: np.ndarray, R: int) -> list[np.ndarray]:
    window = list(past[-2:].copy())
    out = []
    for _ in range(R):
        pair = np.stack([window[-2], window[-1]], axis=0)
        pred = predict_farneback(pair)
        out.append(pred)
        window = [window[-1], pred]
    return out


@torch.no_grad()
def rollout_ml(model: torch.nn.Module, past: np.ndarray, R: int,
               device: torch.device) -> list[np.ndarray]:
    # slice past to the model's expected K (lets us mix models with different k).
    mk = int(getattr(model, "k", past.shape[0]))
    rolling = past[-mk:].copy()
    out = []
    for _ in range(R):
        pred = predict_ml(model, rolling, device)
        out.append(pred)
        rolling = np.concatenate([rolling[1:], pred[None]], axis=0)
    return out


@torch.no_grad()
def rollout_ml_ensemble(model: torch.nn.Module, past: np.ndarray, R: int,
                         device: torch.device, M: int = 8, sample_temp: float = 1.0,
                         seed: int = 0) -> list[np.ndarray]:
    """Probabilistic-head ensemble rollout: M trajectories sampled from per-step
    Gaussian (mu, sigma), accumulated, returned as ensemble mean per step.
    """
    if not getattr(model, "probabilistic", False):
        raise RuntimeError("rollout_ml_ensemble requires a probabilistic model")
    mk = int(getattr(model, "k", past.shape[0]))
    H, W, C = past.shape[1:]
    agg = np.zeros((R, H, W, C), dtype=np.float32)
    gen = torch.Generator(device=device).manual_seed(seed)
    for _ in range(M):
        rolling = past[-mk:].copy()
        for step in range(R):
            x = torch.from_numpy(rolling).float().div_(255.0).permute(0, 3, 1, 2).unsqueeze(0).to(device)
            mu, log_var = model.predict_dist(x)
            sigma = (0.5 * log_var.clamp(min=-8.0, max=4.0)).exp()
            eps = torch.randn(mu.shape, generator=gen, device=device)
            delta = mu + sample_temp * sigma * eps
            last = x[:, -1]
            pred = (last + delta).clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
            agg[step] += pred
            pred_u8 = (pred * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
            rolling = np.concatenate([rolling[1:], pred_u8[None]], axis=0)
    mean = agg / M
    out = [(np.clip(mean[i] * 255.0, 0, 255)).astype(np.uint8) for i in range(R)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, default=Path(__file__).parent / "cache" / "frames_waterfall.npy")
    ap.add_argument("--rollout-run", type=Path, required=True,
                    help="run_dir of rollout-trained ML model")
    ap.add_argument("--singlestep-run", type=Path, default=None,
                    help="optional: run_dir of single-step-trained ML model for comparison")
    ap.add_argument("--R-eval", type=int, default=30, help="number of rollout steps (1 step = 1 frame = 1/30 s)")
    ap.add_argument("--stride", type=int, default=4, help="stride over test starting positions")
    ap.add_argument("--methods", type=str, default=None,
                    help="comma-separated subset of {persistence,linear,farneback,physics_da,physics_4dvar,ml_rollout}; default = all")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="auto",
                    help="'auto' picks mps > cuda > cpu; or pass 'cuda', 'mps', 'cpu'.")
    args = ap.parse_args()

    if args.out is None:
        args.out = args.rollout_run

    frames = load_frames(args.frames)
    cfg = json.loads((args.rollout_run / "config.json").read_text())
    k = int(cfg["k"]); base = int(cfg["base"])
    splits = make_splits(len(frames), k, rollout_steps=args.R_eval)
    print(f"frames {len(frames)}  test_starts={len(splits.test)}  R_eval={args.R_eval}")

    device = resolve_device(args.device)
    rollout_model = build_model(cfg, channels=int(frames.shape[-1])).to(device)
    rollout_model.load_state_dict(
        torch.load(args.rollout_run / "best.pt", map_location=device, weights_only=True)["model"])
    rollout_model.eval()
    print(f"rollout model type: {cfg.get('model', cfg.get('model_type', 'unet'))}")

    singlestep_model = None
    if args.singlestep_run is not None:
        ss_cfg = json.loads((args.singlestep_run / "config.json").read_text())
        singlestep_model = build_model(ss_cfg, channels=int(frames.shape[-1])).to(device)
        singlestep_model.load_state_dict(
            torch.load(args.singlestep_run / "best.pt", map_location=device, weights_only=True)["model"])
        singlestep_model.eval()
        print(f"singlestep model type: {ss_cfg.get('model', ss_cfg.get('model_type', 'unet'))}")

    all_methods = ["persistence", "linear", "farneback", "physics_da", "physics_4dvar",
                   "physics_4dvar_lw15", "ml_rollout"]
    if singlestep_model is not None:
        all_methods.append("ml_singlestep")
    if bool(cfg.get("probabilistic", False)):
        all_methods.append("ml_ensemble8")
    if args.methods is not None:
        wanted = [m.strip() for m in args.methods.split(",")]
        unknown = set(wanted) - set(all_methods)
        if unknown:
            raise SystemExit(f"unknown methods: {unknown}")
        methods = wanted
    else:
        methods = all_methods
    print(f"methods: {methods}")
    err_l1 = {m: np.zeros(args.R_eval) for m in methods}
    counts = 0

    test_starts = splits.test[::args.stride]
    print(f"evaluating on {len(test_starts)} test windows")

    for t in test_starts:
        past = frames[t - k + 1 : t + 1]                     # (K, H, W, 3)
        true_future = frames[t + 1 : t + 1 + args.R_eval]    # (R, H, W, 3)
        # longer-window past for 4D-Var w/ K_analysis=15
        past_lw = frames[max(0, t - 14): t + 1]
        builders = {
            "persistence": lambda: rollout_persistence(past, args.R_eval),
            "linear": lambda: rollout_linear(past, args.R_eval),
            "farneback": lambda: rollout_farneback(past, args.R_eval),
            "physics_da": lambda: rollout_physics_da(past, args.R_eval, smooth_pairs=4),
            "physics_4dvar": lambda: rollout_physics_4dvar(past, args.R_eval,
                                                            time_evolve=False, n_iter=200),
            "physics_4dvar_lw15": lambda: rollout_physics_4dvar_longwindow(past_lw, args.R_eval, n_iter=500),
            "ml_rollout": lambda: rollout_ml(rollout_model, past, args.R_eval, device),
        }
        if singlestep_model is not None:
            builders["ml_singlestep"] = lambda: rollout_ml(singlestep_model, past, args.R_eval, device)
        if bool(cfg.get("probabilistic", False)):
            builders["ml_ensemble8"] = lambda: rollout_ml_ensemble(
                rollout_model, past, args.R_eval, device, M=8, seed=int(t))
        rollouts = {m: builders[m]() for m in methods}
        if singlestep_model is not None:
            rollouts["ml_singlestep"] = rollout_ml(singlestep_model, past, args.R_eval, device)
        for m in methods:
            for s in range(args.R_eval):
                err_l1[m][s] += float(np.mean(np.abs(
                    rollouts[m][s].astype(np.float32) - true_future[s].astype(np.float32))))
        counts += 1

    for m in methods:
        err_l1[m] /= counts

    # save raw + plot
    out_json = {"R_eval": args.R_eval, "n_starts": int(counts),
                "stride": args.stride, "frames_path": str(args.frames),
                "err_l1": {m: err_l1[m].tolist() for m in methods}}
    (args.out / "rollout_eval.json").write_text(json.dumps(out_json, indent=2))

    colors = {"persistence": "#888888", "linear": "#1f77b4",
              "farneback": "#2ca02c", "physics_da": "#9467bd",
              "physics_4dvar": "#8c564b", "physics_4dvar_lw15": "#bcbd22",
              "ml_rollout": "#d62728", "ml_singlestep": "#ff7f0e",
              "ml_ensemble8": "#e377c2"}
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5))
    steps = np.arange(1, args.R_eval + 1)
    for m in methods:
        ax.plot(steps, err_l1[m], color=colors[m], lw=1.8, label=m, marker="o", ms=3)
    ax.set_xlabel("rollout step (frames; 1 frame = 1/30 s)")
    ax.set_ylabel("frame L1 error (0-255), mean over test windows")
    ax.set_title(f"Autoregressive rollout error vs lead time -- waterfall test slice "
                 f"(N={counts} windows)")
    ax.grid(alpha=0.3)
    ax.legend()
    sec_top = ax.secondary_xaxis("top", functions=(lambda s: s / 30.0, lambda x: x * 30.0))
    sec_top.set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(args.out / "rollout_error.png", dpi=140)
    plt.close(fig)

    # log-scale companion
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5))
    for m in methods:
        ax.plot(steps, err_l1[m], color=colors[m], lw=1.8, label=m, marker="o", ms=3)
    ax.set_yscale("log")
    ax.set_xlabel("rollout step")
    ax.set_ylabel("frame L1 error (log scale)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    ax.set_title("Autoregressive rollout error vs lead time (log y)")
    fig.tight_layout()
    fig.savefig(args.out / "rollout_error_log.png", dpi=140)
    plt.close(fig)

    # Print a per-step summary at steps that exist for the given R_eval.
    step_indices = [s for s in (1, 5, 10, 20, 30, 60) if s <= args.R_eval]
    if step_indices[-1] != args.R_eval:
        step_indices.append(args.R_eval)
    header = "{:<14}".format("method") + "".join(f"step{s:<5}" for s in step_indices)
    print("\n=== mean L1 error at rollout step ===")
    print(header)
    for m in methods:
        e = err_l1[m]
        row = "{:<14}".format(m) + "".join(f"{e[s-1]:<9.2f}" for s in step_indices)
        print(row)

    print(f"\nwrote {args.out}/rollout_eval.json")
    print(f"wrote {args.out}/rollout_error.png  rollout_error_log.png")


if __name__ == "__main__":
    main()
