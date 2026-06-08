"""Bar plot comparing baseline / TV / multi-incremental / combined 4D-Var."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).parent


def main() -> None:
    d = json.loads((HERE / "runs" / "sweep_4dvar_nwp_variants.json").read_text())
    variants = list(d["variants"].keys())
    leads = [1, 5, 10, 30, 60]
    nlead = len(leads)
    nvar = len(variants)
    bw = 0.18
    x = np.arange(nlead)

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = ["#5b3a29", "#a8704b", "#8fa850", "#558b6c"]
    for i, (name, err) in enumerate(d["variants"].items()):
        vals = [err[s - 1] for s in leads]
        offset = (i - (nvar - 1) / 2) * bw
        bars = ax.bar(x + offset, vals, bw, color=colors[i], edgecolor="black", lw=0.5, label=name)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"step {s}" for s in leads], fontsize=11)
    ax.set_ylabel("Prediction error (lower is better)", fontsize=12)
    ax.set_title("NWP-inspired 4D-Var variants  (88 test windows, K=5 analysis frames)", fontsize=12)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=10, loc="upper left", framealpha=0.94)
    ax.set_ylim(0, max(max(e) for e in d["variants"].values()) * 1.08)
    fig.tight_layout()
    out = HERE / "runs" / "4dvar_nwp_variants.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
