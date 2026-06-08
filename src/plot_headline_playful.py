"""Playful, story-driven version of the data-scaling crossover plot.

Designed for a general audience: friendly title, region labels, frame-count
+ seconds ticks, on-curve annotations, optional waterfall inset.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as mticker
import numpy as np


HERE = Path(__file__).parent


def main() -> None:
    # ----- load data -----
    ml_inputs = ["runs/data_scaling_sweep.json",
                 "runs/data_scaling_sweep_s43.json",
                 "runs/data_scaling_sweep_s44.json"]
    by_N_ml = {}
    for inp in ml_inputs:
        d = json.loads((HERE / inp).read_text())
        for N, rec in d["per_size"].items():
            by_N_ml.setdefault(int(N), []).append(rec["err_ml"])
    Ns = sorted(by_N_ml.keys())
    step = 30   # 1-second lead
    ml_med = np.array([np.median([s[step - 1] for s in by_N_ml[N]]) for N in Ns])

    d_phys = json.loads((HERE / "runs" / "sweep_4dvar_window.json").read_text())
    by_K = {int(k): rec["err"][step - 1] for k, rec in d_phys["per_K"].items()}
    long_path = HERE / "runs" / "sweep_4dvar_window_long.json"
    if long_path.exists():
        d_long = json.loads(long_path.read_text())
        for k, rec in d_long["per_K"].items():
            by_K[int(k)] = rec["err"][step - 1]
    Ks = sorted(by_K.keys())
    phys = np.array([by_K[k] for k in Ks])

    # ----- crossover (interpolated on log-N) -----
    flat = float(np.median(phys))
    log_n = np.log(Ns)
    ncross = None
    for i in range(len(Ns) - 1):
        if (ml_med[i] - flat) * (ml_med[i + 1] - flat) < 0:
            a, b = log_n[i], log_n[i + 1]
            ya, yb = ml_med[i] - flat, ml_med[i + 1] - flat
            ncross = float(np.exp(a - ya * (b - a) / (yb - ya)))
            break

    # ----- figure -----
    fig, ax = plt.subplots(figsize=(11.5, 7.2))

    x_lo, x_hi = 4, 2000
    y_lo, y_hi = 5, 15.6

    # shaded regions
    ax.axvspan(x_lo, ncross, color="#f6e4e4", alpha=0.6, zorder=0)
    ax.axvspan(ncross, x_hi, color="#e6f0e2", alpha=0.6, zorder=0)
    ax.text(np.exp(np.log(x_lo * ncross) / 2), y_hi - 0.4,
            "Too little data: physics wins",
            ha="center", va="top", fontsize=12.5, color="#7a4040",
            fontweight="bold", style="italic")
    ax.text(np.exp(np.log(ncross * x_hi) / 2), y_hi - 0.4,
            "Enough data: ML wins",
            ha="center", va="top", fontsize=12.5, color="#2f6b2c",
            fontweight="bold", style="italic")

    # crossover line + label
    ax.axvline(ncross, color="black", lw=1.4, ls="--", alpha=0.55)
    ax.text(ncross, y_lo + 0.1,
            f"~{int(round(ncross))} frames\n≈ {ncross / 30:.1f} sec\n(data threshold)",
            ha="center", va="bottom", fontsize=10.5, color="black",
            bbox=dict(facecolor="white", edgecolor="none", pad=2.2, alpha=0.85))

    # curves
    ml_line, = ax.plot(Ns, ml_med, "o-", color="#d62728", lw=3.2, ms=12,
                       label="Neural network: learns with practice",
                       solid_capstyle="round", zorder=4)
    ph_line, = ax.plot(Ks, phys, "s-", color="#5b3a29", lw=3.2, ms=12,
                       label="Physics model: strong start, early ceiling",
                       solid_capstyle="round", zorder=4)

    # on-curve annotations
    ax.annotate("ML has barely\nseen the waterfall",
                xy=(Ns[0], ml_med[0]),
                xytext=(Ns[0] * 1.4, ml_med[0] + 0.5),
                fontsize=11.5, color="#7a1a1a", ha="left", va="bottom",
                arrowprops=dict(arrowstyle="->", color="#7a1a1a", lw=1.1, alpha=0.65))

    ax.annotate("Crossover:\nML catches physics",
                xy=(ncross, flat),
                xytext=(ncross * 1.55, flat + 2.0),
                fontsize=11.5, color="black", ha="left", va="bottom",
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2))

    ax.annotate("ML has watched\nenough",
                xy=(Ns[-1], ml_med[-1]),
                xytext=(Ns[-1] * 0.68, ml_med[-1] - 1.4),
                fontsize=11.5, color="#7a1a1a", ha="right", va="top",
                arrowprops=dict(arrowstyle="->", color="#7a1a1a", lw=1.1, alpha=0.65))

    k_min_idx = int(np.argmin(phys))
    ax.annotate("Physics starts strong,\nthen hits its ceiling",
                xy=(Ks[k_min_idx], phys[k_min_idx]),
                xytext=(7.5, 9.4),
                fontsize=11.5, color="#3d2d23", ha="center", va="bottom",
                arrowprops=dict(arrowstyle="->", color="#3d2d23", lw=1.2))

    # axes
    ax.set_xscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    tick_locs = [5, 10, 50, 100, 300, 1000]
    ax.xaxis.set_major_locator(mticker.FixedLocator(tick_locs))
    def fmt_xtick(x, _):
        sec = x / 30
        if sec < 1:
            sec_str = f"{sec * 1000:.0f} ms"
        elif sec < 10:
            sec_str = f"{sec:.1f} s"
        else:
            sec_str = f"{sec:.0f} s"
        return f"{int(x):,}\n({sec_str})"
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_xtick))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_major_locator(mticker.MultipleLocator(2))

    ax.set_xlabel("Amount of waterfall information available\n"
                  "(frames — or seconds of video)",
                  fontsize=13, labelpad=8)
    ax.set_ylabel("Prediction error after 1 second\n(lower is better)",
                  fontsize=13)

    # title + subtitle
    fig.suptitle("How much waterfall does ML need before it beats physics?",
                 fontsize=17, fontweight="bold", y=0.98)
    ax.set_title("Prediction error after 1 second.  Lower is better.",
                 fontsize=11.5, style="italic", color="#555", pad=8)

    # legend
    ax.legend(loc="lower left", fontsize=11, framealpha=0.92, edgecolor="#ccc")
    ax.grid(alpha=0.35, which="major", color="white", lw=1.2, zorder=1)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = HERE / "runs" / "headline_playful.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
