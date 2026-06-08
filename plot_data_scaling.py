"""Aggregate seed runs of the data-scaling sweep into a single publication plot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+",
                    default=["runs/data_scaling_sweep.json",
                             "runs/data_scaling_sweep_s43.json",
                             "runs/data_scaling_sweep_s44.json"])
    ap.add_argument("--out", type=Path, default=HERE / "runs" / "data_scaling_aggregate.png")
    args = ap.parse_args()

    # collect: data[N][step] -> list of ML errors across seeds; 4D-Var is identical -> just take one
    by_N_ml = {}
    by_N_phys = {}
    for inp in args.inputs:
        d = json.loads(Path(inp).read_text())
        for N, rec in d["per_size"].items():
            N = int(N)
            by_N_ml.setdefault(N, []).append(rec["err_ml"])
            by_N_phys.setdefault(N, []).append(rec["err_phys"])
    sizes = sorted(by_N_ml.keys())
    steps_n = len(by_N_ml[sizes[0]][0])

    # at each lead time, compute median + min/max across seeds (robust to tail blowups)
    def stats(arr: list[list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = np.array(arr)                                                # (n_seeds, R)
        return np.median(a, axis=0), a.min(axis=0), a.max(axis=0)

    ml_med, ml_lo, ml_hi = {}, {}, {}
    ph_med = {}
    for N in sizes:
        m, lo, hi = stats(by_N_ml[N])
        ml_med[N], ml_lo[N], ml_hi[N] = m, lo, hi
        ph_med[N], _, _ = stats(by_N_phys[N])

    # Single-panel headline plot at 1-second lead.
    step_headline = 30
    fig_h, ax_h = plt.subplots(1, 1, figsize=(9, 6))
    ml_h = np.array([ml_med[N][step_headline - 1] for N in sizes])
    lo_h = np.array([ml_lo[N][step_headline - 1] for N in sizes])
    hi_h = np.array([ml_hi[N][step_headline - 1] for N in sizes])
    ph_h = np.mean([ph_med[N][step_headline - 1] for N in sizes])
    ax_h.fill_between(sizes, lo_h, hi_h, color="#d62728", alpha=0.18,
                      label="ML seed range (min-max over 3 random subsamples)")
    ax_h.plot(sizes, ml_h, "o-", color="#d62728", lw=2.5, ms=10, label="Swin ML (median)")
    ax_h.axhline(ph_h, color="#8c564b", lw=2.2, ls="--",
                 label=f"4D-Var ({ph_h:.2f}, data-independent)")
    # crossover annotation
    log_n = np.log(sizes)
    for i in range(len(sizes) - 1):
        if (ml_h[i] - ph_h) * (ml_h[i + 1] - ph_h) < 0:
            a, b = log_n[i], log_n[i + 1]
            ya, yb = ml_h[i] - ph_h, ml_h[i + 1] - ph_h
            ncross = float(np.exp(a - ya * (b - a) / (yb - ya)))
            ax_h.axvline(ncross, color="gray", lw=1.2, ls=":")
            ax_h.scatter([ncross], [ph_h], color="black", s=60, zorder=5)
            ax_h.annotate(f"ML beats 4D-Var\nwhen N >= {ncross:.0f}",
                          xy=(ncross, ph_h), xytext=(ncross * 1.6, ph_h * 1.55),
                          fontsize=11, ha="left",
                          arrowprops=dict(arrowstyle="->", color="black", lw=1.0))
            break
    ax_h.set_xscale("log"); ax_h.set_yscale("log")
    ax_h.set_xlabel("training samples", fontsize=12)
    ax_h.set_ylabel("rollout L1 error at 1-second lead (0-255)", fontsize=12)
    ax_h.set_title("ML vs 4D-Var rollout error at 1-second lead, by training-set size\n"
                   "(stabilised 216x88 waterfall, Swin K=5 base=48, 88 test windows)",
                   fontsize=12)
    ax_h.grid(alpha=0.3, which="both")
    ax_h.legend(fontsize=10, loc="upper right")
    fig_h.tight_layout()
    headline_path = args.out.with_name("data_scaling_headline.png")
    fig_h.savefig(headline_path, dpi=160)
    plt.close(fig_h)
    print(f"wrote {headline_path}")

    # Detailed 3-panel plot.
    leads = [(5, "step 5 (0.17 s)"), (30, "step 30 (1.0 s)"), (60, "step 60 (2.0 s)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharex=True)
    for ax, (step, title) in zip(axes, leads):
        ml = np.array([ml_med[N][step - 1] for N in sizes])
        lo = np.array([ml_lo[N][step - 1] for N in sizes])
        hi = np.array([ml_hi[N][step - 1] for N in sizes])
        ph = np.mean([ph_med[N][step - 1] for N in sizes])             # data-independent

        ax.fill_between(sizes, lo, hi, color="#d62728", alpha=0.18, label="ML seed range (min-max)")
        ax.plot(sizes, ml, "o-", color="#d62728", lw=2.2, ms=7, label="Swin ML (median over 3 seeds)")
        ax.axhline(ph, color="#8c564b", lw=1.8, ls="--", label=f"4D-Var ({ph:.2f}, data-independent)")

        # Find approximate crossover (interpolate on the median curve in log-N)
        log_n = np.log(sizes)
        # interpolate medians at each N, find where ml(log_n) crosses ph
        idx_cross = None
        for i in range(len(sizes) - 1):
            if (ml[i] - ph) * (ml[i + 1] - ph) < 0:
                # linear interp in log-N
                a, b = log_n[i], log_n[i + 1]
                ya, yb = ml[i] - ph, ml[i + 1] - ph
                tcross = a - ya * (b - a) / (yb - ya)
                idx_cross = np.exp(tcross)
                break
        if idx_cross is not None:
            ax.axvline(idx_cross, color="gray", lw=1, ls=":")
            ax.text(idx_cross * 1.05, ax.get_ylim()[0] + 0.1 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                    f"crossover\nN ≈ {idx_cross:.0f}", color="gray", fontsize=9)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("training samples (log)")
        ax.set_ylabel("frame L1 error (0-255, log)")
        ax.set_title(title)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("ML performance vs training-set size: ML beats 4D-Var only when training data is sufficient\n"
                 "(stabilised 216x88 grayscale waterfall, R=60 rollout, 88 test windows, 3 random subsamples per size)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"wrote {args.out}")

    # Print summary table
    print()
    print("Median ML error vs N (across 3 seeds):")
    print(f"{'N':>6}  {'step5':>14}  {'step30':>14}  {'step60':>14}")
    for N in sizes:
        s5 = f"{ml_med[N][4]:.2f} [{ml_lo[N][4]:.2f}-{ml_hi[N][4]:.2f}]"
        s30 = f"{ml_med[N][29]:.2f} [{ml_lo[N][29]:.2f}-{ml_hi[N][29]:.2f}]"
        s60 = f"{ml_med[N][59]:.2f} [{ml_lo[N][59]:.2f}-{ml_hi[N][59]:.2f}]"
        print(f"{N:>6}  {s5:>14}  {s30:>14}  {s60:>14}")
    print()
    print(f"4D-Var (constant across N): step5={np.mean([ph_med[N][4] for N in sizes]):.2f}, "
          f"step30={np.mean([ph_med[N][29] for N in sizes]):.2f}, "
          f"step60={np.mean([ph_med[N][-1] for N in sizes]):.2f}")


if __name__ == "__main__":
    main()
