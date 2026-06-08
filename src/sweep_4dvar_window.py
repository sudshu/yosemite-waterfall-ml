"""Sweep 4D-Var analysis-window size K_analysis on the same 88 test windows.

Same eval protocol as the ML data-scaling sweep so the two curves are directly
comparable. 4D-Var has no training data; instead its "data input" is the K
most recent observed frames at each test starting position.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from baselines import rollout_physics_4dvar, rollout_physics_4dvar_longwindow
from data import load_frames, make_splits


HERE = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path,
                    default=HERE / "cache" / "frames_waterfall_stab_gray.npy")
    ap.add_argument("--Ks", type=int, nargs="+",
                    default=[5, 10, 15, 20, 30, 40, 60])
    ap.add_argument("--R", type=int, default=60)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out", type=Path,
                    default=HERE / "runs" / "sweep_4dvar_window.json")
    args = ap.parse_args()

    frames = load_frames(args.frames)
    splits = make_splits(len(frames), k=5, rollout_steps=args.R)
    starts = splits.test[::args.stride]
    print(f"{len(starts)} test windows, R={args.R}")

    results = {"Ks": args.Ks, "R": args.R, "n_windows": int(len(starts)),
               "per_K": {}}

    import sys
    for K in args.Ks:
        err = np.zeros(args.R, dtype=np.float64)
        n = 0
        for t in starts:
            t = int(t)
            if t - K + 1 < 0:
                continue
            past = frames[t - K + 1: t + 1]
            real = frames[t + 1: t + 1 + args.R]
            if K == 5:
                roll = rollout_physics_4dvar(past, args.R, time_evolve=False, n_iter=200)
            else:
                roll = rollout_physics_4dvar_longwindow(past, args.R, n_iter=300)
            arr = np.stack(roll, axis=0)
            err += np.abs(real.astype(np.float32) - arr.astype(np.float32)).mean(axis=(1, 2, 3))
            n += 1
        err /= n
        results["per_K"][str(K)] = {"err": err.tolist(), "n_windows": n}
        # incremental save so progress survives crashes / interrupts
        args.out.write_text(json.dumps(results, indent=2))
        print(f"  K={K:>3}  step5={err[4]:.2f}  step30={err[29]:.2f}  step60={err[-1]:.2f}  (mean over {n} windows)", flush=True)
        sys.stdout.flush()

    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
