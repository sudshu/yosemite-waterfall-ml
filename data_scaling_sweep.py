"""Training-set-size sweep for ML vs 4D-Var.

For each training size N in --sizes, trains a fresh Swin K=5 base=48 + temporal-
context model on a random subset of the full training set, then evaluates rollout
on the same fixed test split (R=60, stride=4). 4D-Var (which uses no training
data) is evaluated once on the same test windows for reference.

The output plot shows ML rollout L1 vs training size, with 4D-Var as a constant
horizontal line, at several lead times.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from baselines import rollout_physics_4dvar
from data import load_frames, make_splits
from rollout_eval import build_model, rollout_ml


HERE = Path(__file__).parent


PYTHON = "/mnt/data3/pandeysu/miniconda3/envs/ml-wind-pblh/bin/python3"


def run_one(size: int, seed: int, frames_path: Path, epochs: int, gpu: int) -> Path:
    """Train one model at given training size. Returns the run_dir created."""
    cmd = [
        PYTHON, "train_rollout.py",
        "--frames", str(frames_path),
        "--k", "5",
        "--epochs", str(epochs),
        "--schedule", "0:1,15:2,30:4",
        "--R-max", "4",
        "--base", "48",
        "--batch-size", "8",
        "--num-workers", "4",
        "--model", "swin",
        "--temporal-context",
        "--train-size", str(size),
        "--train-seed", str(seed),
    ]
    log = HERE / "runs" / f"sweep_N{size}_s{seed}.log"
    env = {"CUDA_VISIBLE_DEVICES": str(gpu), "PATH": "/usr/bin:/bin"}
    import os
    env = {**os.environ, **env}
    print(f"[size={size} seed={seed} gpu={gpu}] training, logs -> {log}")
    t0 = time.time()
    with open(log, "w") as f:
        proc = subprocess.run(cmd, cwd=str(HERE), env=env,
                              stdout=f, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"training failed for size={size} seed={seed}, see {log}")

    # Find the just-created run directory (most recent _rollout_unet under runs/).
    runs = sorted((HERE / "runs").glob("*_rollout_unet"), key=lambda p: p.stat().st_mtime)
    run_dir = runs[-1]
    print(f"  finished in {dt/60:.1f} min  -> {run_dir.name}")
    return run_dir


def eval_rollout(run_dir: Path, frames_path: Path, R: int, stride: int, gpu: int) -> dict:
    """Roll out the trained model + 4D-Var on the same test windows."""
    frames = load_frames(frames_path)
    cfg = json.loads((run_dir / "config.json").read_text())
    k = int(cfg["k"])
    splits = make_splits(len(frames), k, rollout_steps=R)
    device = torch.device(f"cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    model = build_model(cfg, channels=int(frames.shape[-1])).to(device)
    model.load_state_dict(
        torch.load(run_dir / "best.pt", map_location=device, weights_only=True)["model"])
    model.eval()

    test_starts = splits.test[::stride]
    err_ml = np.zeros(R, dtype=np.float64)
    err_phys = np.zeros(R, dtype=np.float64)
    n = 0
    for t in test_starts:
        t = int(t)
        past = frames[t - k + 1: t + 1]
        real = frames[t + 1: t + 1 + R]
        ml = np.stack(rollout_ml(model, past, R, device), axis=0)
        phys = np.stack(rollout_physics_4dvar(past, R, time_evolve=False, n_iter=200), axis=0)
        err_ml += np.abs(real.astype(np.float32) - ml.astype(np.float32)).mean(axis=(1, 2, 3))
        err_phys += np.abs(real.astype(np.float32) - phys.astype(np.float32)).mean(axis=(1, 2, 3))
        n += 1
    err_ml /= n; err_phys /= n
    return {"err_ml": err_ml.tolist(), "err_phys": err_phys.tolist(),
            "n_windows": n, "R": R}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path,
                    default=HERE / "cache" / "frames_waterfall_stab_gray.npy")
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[50, 100, 200, 400, 700, 1090])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--R", type=int, default=60)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--out", type=Path,
                    default=HERE / "runs" / "data_scaling_sweep.json")
    ap.add_argument("--plot", type=Path,
                    default=HERE / "runs" / "data_scaling_sweep.png")
    args = ap.parse_args()

    results = {"sizes": args.sizes, "R": args.R, "stride": args.stride,
               "seed": args.seed, "epochs": args.epochs,
               "per_size": {}}
    for N in args.sizes:
        run_dir = run_one(N, args.seed, args.frames, args.epochs, args.gpu)
        ev = eval_rollout(run_dir, args.frames, args.R, args.stride, args.gpu)
        results["per_size"][str(N)] = {"run_dir": str(run_dir), **ev}
        # save incrementally so partial progress survives crashes
        args.out.write_text(json.dumps(results, indent=2))
        print(f"  wrote {args.out}")

    # plot at three lead times
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), sharex=True)
    for ax, step, title in zip(axes, [5, 30, 60], ["step 5 (0.17 s)", "step 30 (1.0 s)", "step 60 (2.0 s)"]):
        ml_vals = [results["per_size"][str(N)]["err_ml"][step - 1] for N in args.sizes]
        ph_vals = [results["per_size"][str(N)]["err_phys"][step - 1] for N in args.sizes]
        ax.plot(args.sizes, ml_vals, "o-", color="#d62728", lw=2, ms=6, label="Swin (ML)")
        # 4D-Var is data-independent -> single mean horizontal line + faint markers
        ax.axhline(np.mean(ph_vals), color="#8c564b", lw=1.6, ls="--",
                   label=f"4D-Var (mean={np.mean(ph_vals):.2f})")
        ax.plot(args.sizes, ph_vals, "s", color="#8c564b", ms=4, alpha=0.5)
        ax.set_xscale("log")
        ax.set_xlabel("training samples")
        ax.set_ylabel("frame L1 error (0-255)")
        ax.set_title(title)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=9)
    fig.suptitle("ML vs 4D-Var rollout error vs training-set size  (stabilised waterfall, R=60, 88 test windows)")
    fig.tight_layout()
    fig.savefig(args.plot, dpi=140)
    plt.close(fig)
    print(f"wrote plot {args.plot}")


if __name__ == "__main__":
    main()
