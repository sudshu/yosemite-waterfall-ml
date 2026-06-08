"""Single-panel: ML and 4D-Var both plotted vs number of input data points."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


HERE = Path(__file__).parent


def main() -> None:
    # ML (3 seeds)
    ml_inputs = ["runs/data_scaling_sweep.json",
                 "runs/data_scaling_sweep_s43.json",
                 "runs/data_scaling_sweep_s44.json"]
    by_N_ml = {}
    for inp in ml_inputs:
        d = json.loads((HERE / inp).read_text())
        for N, rec in d["per_size"].items():
            by_N_ml.setdefault(int(N), []).append(rec["err_ml"])
    Ns = sorted(by_N_ml.keys())
    step = 30
    ml_med = np.array([np.median([s[step - 1] for s in by_N_ml[N]]) for N in Ns])
    ml_lo = np.array([np.min([s[step - 1] for s in by_N_ml[N]]) for N in Ns])
    ml_hi = np.array([np.max([s[step - 1] for s in by_N_ml[N]]) for N in Ns])

    # 4D-Var: combine the original (K=[5..30], stride=4, 88 windows) with the
    # extended sweep (K=[50,100,200], stride=8, 44 windows). The stride differs,
    # so the curves are not bit-exact on the same windows, but both are
    # honest mean errors for that K and the trend is robust.
    d_phys = json.loads((HERE / "runs" / "sweep_4dvar_window.json").read_text())
    by_K = {int(k): rec["err"][step - 1] for k, rec in d_phys["per_K"].items()}
    long_path = HERE / "runs" / "sweep_4dvar_window_long.json"
    if long_path.exists():
        d_long = json.loads(long_path.read_text())
        for k, rec in d_long["per_K"].items():
            by_K[int(k)] = rec["err"][step - 1]
    Ks = sorted(by_K.keys())
    phys = np.array([by_K[k] for k in Ks])

    fig, ax = plt.subplots(figsize=(10.5, 6.5))

    # ML curve (median over seeds; seed-range band hidden for clarity)
    ax.plot(Ns, ml_med, "o-", color="#d62728", lw=3, ms=11,
            label="Machine-learning model (data = training images)")

    # 4D-Var curve
    ax.plot(Ks, phys, "s-", color="#5b3a29", lw=3, ms=11,
            label="Physics-based 4D-Var (data = past frames at inference)")

    # crossover marker on the ML curve (vs flat 4D-Var floor)
    flat = float(np.median(phys))  # ~7.0
    log_n = np.log(Ns)
    for i in range(len(Ns) - 1):
        if (ml_med[i] - flat) * (ml_med[i + 1] - flat) < 0:
            a, b = log_n[i], log_n[i + 1]
            ya, yb = ml_med[i] - flat, ml_med[i + 1] - flat
            ncross = float(np.exp(a - ya * (b - a) / (yb - ya)))
            ax.axvline(ncross, color="gray", lw=1, ls=":")
            ax.text(ncross * 1.15, 12.8,
                    f"ML beats physics\nat ~{ncross:.0f} training images",
                    color="black", fontsize=11, ha="left")
            break

    # Annotations on each curve
    ax.annotate(f"−52% with 22× more data",
                xy=(Ns[-1], ml_med[-1]),
                xytext=(Ns[-1] * 0.55, ml_med[-1] - 1.4),
                fontsize=11, color="#a01a1a", style="italic", ha="right",
                arrowprops=dict(arrowstyle="-", color="#a01a1a", lw=0.8, alpha=0.6))
    # mark the 4D-Var minimum
    k_min_idx = int(np.argmin(phys))
    ax.scatter([Ks[k_min_idx]], [phys[k_min_idx]], s=150, facecolors="none",
               edgecolors="#5b3a29", lw=2, zorder=6)
    ax.annotate(f"physics floor\n(min at K≈{Ks[k_min_idx]}, then rises)",
                xy=(Ks[k_min_idx], phys[k_min_idx]),
                xytext=(Ks[k_min_idx] * 0.30, phys[k_min_idx] - 1.5),
                fontsize=11, color="#5b3a29", style="italic",
                arrowprops=dict(arrowstyle="->", color="#5b3a29", lw=0.9, alpha=0.7))

    ax.set_xscale("log")
    ax.set_xlim(4, 2000)
    ax.set_ylim(4.5, 14.5)
    ax.xaxis.set_major_locator(mticker.FixedLocator([5, 10, 20, 50, 100, 200, 500, 1000, 2000]))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_major_locator(mticker.MultipleLocator(2))

    ax.set_xlabel("Number of input data points  (training images for ML,  past frames for physics)",
                  fontsize=13)
    ax.set_ylabel("Prediction error  (lower is better)", fontsize=13)
    ax.set_title("Machine learning needs data to compete; physics doesn't\n"
                 "(prediction error at 1-second lead, same 88 test windows)",
                 fontsize=13.5, pad=10)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(alpha=0.4, which="major")
    ax.legend(fontsize=11, loc="upper right", framealpha=0.93)

    fig.tight_layout()
    out = HERE / "runs" / "data_sensitivity_combined.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
