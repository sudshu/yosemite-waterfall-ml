"""Side-by-side: how each method's prediction error depends on its 'data input'.

Left: ML model error vs number of training images.
Right: 4D-Var error vs number of past frames used for its inference-time analysis.

Both at step 30 (1-second lead), same 88 test windows.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


HERE = Path(__file__).parent


def main() -> None:
    # ML sweep (3 seeds)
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

    # 4D-Var sweep
    d_phys = json.loads((HERE / "runs" / "sweep_4dvar_window.json").read_text())
    Ks = sorted(int(k) for k in d_phys["per_K"].keys())
    phys = np.array([d_phys["per_K"][str(K)]["err"][step - 1] for K in Ks])

    # Plot
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 6.5), sharey=True)

    # Left: ML
    axL.fill_between(Ns, np.minimum(ml_lo, 22), np.minimum(ml_hi, 22),
                     color="#d62728", alpha=0.18, label="ML range (3 random training subsets)")
    axL.plot(Ns, ml_med, "o-", color="#d62728", lw=3, ms=11, label="Machine-learning model")
    axL.axhline(phys[0], color="#5b3a29", lw=2.2, ls="--", alpha=0.7,
                label=f"Physics-based model (K=5, for reference)")
    axL.set_xscale("log")
    axL.set_xlim(40, 1500)
    axL.xaxis.set_major_locator(mticker.FixedLocator([50, 100, 200, 500, 1000]))
    axL.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    axL.xaxis.set_minor_locator(mticker.NullLocator())
    axL.set_xlabel("Number of TRAINING images", fontsize=14)
    axL.set_ylabel("Prediction error  (lower is better)", fontsize=14)
    axL.set_title("ML model: error drops sharply with more training data",
                  fontsize=13, pad=10)
    axL.tick_params(axis="both", labelsize=12)
    axL.grid(alpha=0.4)
    axL.legend(fontsize=11, loc="upper right")
    # add a faint arrow showing improvement
    axL.annotate("", xy=(1090, ml_med[-1]), xytext=(50, ml_med[0]),
                 arrowprops=dict(arrowstyle="->", color="#a01a1a", lw=1.5, alpha=0.45))
    axL.text(180, 11, "-52%\nimprovement", color="#a01a1a", fontsize=12,
             ha="center", style="italic")

    # Right: 4D-Var
    axR.plot(Ks, phys, "s-", color="#5b3a29", lw=3, ms=11, label="Physics-based model (4D-Var)")
    axR.set_xscale("log")
    axR.set_xlim(4, 50)
    axR.xaxis.set_major_locator(mticker.FixedLocator([5, 10, 20, 30]))
    axR.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x)}"))
    axR.xaxis.set_minor_locator(mticker.NullLocator())
    axR.set_xlabel("Number of past frames used at inference\n(physics model has no training set)", fontsize=14)
    axR.set_title("Physics model: error barely changes with more observation data",
                  fontsize=13, pad=10)
    axR.tick_params(axis="both", labelsize=12)
    axR.grid(alpha=0.4)
    axR.legend(fontsize=11, loc="upper right")
    axR.annotate("", xy=(Ks[-1], phys[-1]), xytext=(Ks[0], phys[0]),
                 arrowprops=dict(arrowstyle="->", color="#5b3a29", lw=1.5, alpha=0.45))
    drop_pct = (phys[0] - phys[-1]) / phys[0] * 100
    axR.text(np.sqrt(Ks[0] * Ks[-1]), phys[0] - 0.4,
             f"only -{drop_pct:.0f}%\nimprovement", color="#5b3a29", fontsize=12,
             ha="center", style="italic")

    # Shared y settings
    axL.set_ylim(4.5, 14.5)
    axL.yaxis.set_major_locator(mticker.MultipleLocator(2))

    fig.suptitle("Sensitivity to data: machine learning vs. physics-based model\n"
                 "(prediction error at 1-second lead, same 88 test windows)",
                 fontsize=14)
    fig.tight_layout()
    out = HERE / "runs" / "data_sensitivity_comparison.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")
    print()
    print(f"ML  step30: N=50 -> N=1090  : {ml_med[0]:.2f} -> {ml_med[-1]:.2f}  ({(ml_med[-1]-ml_med[0])/ml_med[0]*100:+.1f}%)")
    print(f"4DV step30: K=5  -> K={Ks[-1]:>3}    : {phys[0]:.2f} -> {phys[-1]:.2f}  ({(phys[-1]-phys[0])/phys[0]*100:+.1f}%)")


if __name__ == "__main__":
    main()
