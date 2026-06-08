"""Benchmark NWP-inspired 4D-Var variants (TV, multi-incremental, combined)
against the baseline on the same 88 test windows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from baselines import (
    rollout_physics_4dvar,
    rollout_physics_4dvar_multires,
    rollout_physics_4dvar_tv,
)
from data import load_frames, make_splits


HERE = Path(__file__).parent


def err(rollout, real):
    arr = np.stack(rollout, axis=0)
    return np.abs(real.astype(np.float32) - arr.astype(np.float32)).mean(axis=(1, 2, 3))


def main() -> None:
    frames = load_frames(HERE / "cache" / "frames_waterfall_stab_gray.npy")
    splits = make_splits(len(frames), k=5, rollout_steps=60)
    starts = splits.test[::4]
    print(f"{len(starts)} test windows", flush=True)

    variants = {
        "baseline (L2 smooth)":    lambda past, R: rollout_physics_4dvar(past, R, time_evolve=False, n_iter=250),
        "TV smooth":               lambda past, R: rollout_physics_4dvar_tv(past, R, lambda_smooth=0.05, n_iter=250),
        "multi-incremental (L2)":  lambda past, R: rollout_physics_4dvar_multires(past, R, n_iter_per_level=100, use_tv=False),
        "multi-incremental + TV":  lambda past, R: rollout_physics_4dvar_multires(past, R, n_iter_per_level=100, use_tv=True, lambda_smooth=0.05),
    }
    results = {name: np.zeros(60, dtype=np.float64) for name in variants}
    counts = 0
    for t in starts:
        t = int(t)
        past = frames[t - 4: t + 1]
        real = frames[t + 1: t + 61]
        for name, fn in variants.items():
            results[name] += err(fn(past, 60), real)
        counts += 1
    for name in variants:
        results[name] /= counts

    print()
    print(f"{'variant':<28} {'step1':>7}  {'step5':>7}  {'step10':>7}  {'step30':>7}  {'step60':>7}", flush=True)
    out = {"variants": {}, "n_windows": int(counts)}
    for name, e in results.items():
        print(f"{name:<28} {e[0]:.2f}    {e[4]:.2f}    {e[9]:.2f}    {e[29]:.2f}    {e[-1]:.2f}", flush=True)
        out["variants"][name] = e.tolist()
    (HERE / "runs" / "sweep_4dvar_nwp_variants.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote runs/sweep_4dvar_nwp_variants.json", flush=True)


if __name__ == "__main__":
    main()
