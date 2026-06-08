"""Plain-language headline plot of the data-scaling experiment."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


HERE = Path(__file__).parent


def main() -> None:
    inputs = ["runs/data_scaling_sweep.json",
              "runs/data_scaling_sweep_s43.json",
              "runs/data_scaling_sweep_s44.json"]
    by_N_ml: dict[int, list[list[float]]] = {}
    by_N_phys: dict[int, list[list[float]]] = {}
    for inp in inputs:
        d = json.loads(Path(inp).read_text())
        for N, rec in d["per_size"].items():
            N = int(N)
            by_N_ml.setdefault(N, []).append(rec["err_ml"])
            by_N_phys.setdefault(N, []).append(rec["err_phys"])
    sizes = sorted(by_N_ml.keys())
    step = 30  # 1-second lead

    ml_arr = np.array([np.median([s[step - 1] for s in by_N_ml[N]]) for N in sizes])
    ml_lo = np.array([np.min([s[step - 1] for s in by_N_ml[N]]) for N in sizes])
    ml_hi = np.array([np.max([s[step - 1] for s in by_N_ml[N]]) for N in sizes])
    ph_mean = float(np.mean([np.mean([s[step - 1] for s in by_N_phys[N]]) for N in sizes]))

    fig, ax = plt.subplots(figsize=(10, 6.5))

    # Shaded background "regions" with text labels
    log_n = np.log(sizes)
    # crossover
    ncross = None
    for i in range(len(sizes) - 1):
        if (ml_arr[i] - ph_mean) * (ml_arr[i + 1] - ph_mean) < 0:
            a, b = log_n[i], log_n[i + 1]
            ya, yb = ml_arr[i] - ph_mean, ml_arr[i + 1] - ph_mean
            ncross = float(np.exp(a - ya * (b - a) / (yb - ya)))
            break
    y_lo, y_hi = 5.0, 18.0
    if ncross is not None:
        ax.axvspan(40, ncross, color="#fcecec", alpha=0.6, zorder=0)
        ax.axvspan(ncross, 1500, color="#eef5ec", alpha=0.6, zorder=0)
        ax.text(np.exp(np.log(40 * ncross) / 2), y_hi * 0.96,
                "physics model wins",
                ha="center", va="top", fontsize=14, color="#7a4040", fontweight="bold")
        ax.text(np.exp(np.log(ncross * 1500) / 2), y_hi * 0.96,
                "ML model wins",
                ha="center", va="top", fontsize=14, color="#2f6b2c", fontweight="bold")

    # Data
    ax.fill_between(sizes, np.minimum(ml_lo, y_hi), np.minimum(ml_hi, y_hi),
                    color="#d62728", alpha=0.20, label="ML range (3 random training subsets)")
    ax.plot(sizes, ml_arr, "o-", color="#d62728", lw=3, ms=12,
            label="Machine-learning model", zorder=4)
    ax.axhline(ph_mean, color="#5b3a29", lw=3, ls="--",
               label=f"Physics-based model (does not change with data)", zorder=3)

    # Crossover marker
    if ncross is not None:
        ax.scatter([ncross], [ph_mean], s=140, color="black", zorder=5)
        ax.annotate(f"crossover near\n{ncross:.0f} training images",
                    xy=(ncross, ph_mean), xytext=(ncross * 1.7, ph_mean - 2.1),
                    fontsize=13, ha="center",
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.4))

    # Axes
    ax.set_xscale("log")
    ax.set_xlim(40, 1500)
    ax.set_ylim(y_lo, y_hi)
    tick_locs = [50, 100, 200, 500, 1000]
    ax.xaxis.set_major_locator(mticker.FixedLocator(tick_locs))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_major_locator(mticker.MultipleLocator(2))

    ax.set_xlabel("Number of training images", fontsize=14)
    ax.set_ylabel("Prediction error  (lower is better)", fontsize=14)
    ax.set_title("Does machine learning beat the physics model?  It depends on training data.",
                 fontsize=14, pad=12)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(alpha=0.4, which="major", color="white", lw=1.2, zorder=1)
    ax.legend(fontsize=11.5, loc="lower left", framealpha=0.92)

    fig.tight_layout()
    out = HERE / "runs" / "data_scaling_headline_clean.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
