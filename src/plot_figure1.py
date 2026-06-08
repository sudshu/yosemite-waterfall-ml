"""Figure 1 of the blog post: the waterfall and the crop region.

Two clean panels (no temporal-std map):
  Left  — a colour frame of the full scene with the crop bounding box
           drawn in cyan.
  Right — the cropped region we actually use for the experiment.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent


def main() -> None:
    full = np.load(HERE / "cache" / "frames_192x320.npy")          # (T, H, W, 3) uint8
    crop = np.load(HERE / "cache" / "frames_waterfall_large.npy")    # (T, 216, 88, 3) -- matches the bbox

    bbox = (25, 241, 42, 130)                                       # y0, y1, x0, x1
    fr = full.shape[0] // 3                                  # pick a frame deep into the clip
    full_frame = full[fr]
    crop_frame = crop[fr]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 7),
                                    gridspec_kw={"width_ratios": [1, 0.65]})

    # left panel: the full scene with bbox
    axL.imshow(full_frame)
    y0, y1, x0, x1 = bbox
    rect = patches.Rectangle(
        (x0, y0), x1 - x0, y1 - y0,
        linewidth=2.4, edgecolor="#06d6f7", facecolor="none", zorder=4,
    )
    axL.add_patch(rect)
    axL.annotate("we focus here", xy=((x0 + x1) / 2, y1 + 4),
                  xytext=((x0 + x1) / 2, y1 + 38),
                  fontsize=14, color="#06768a", fontweight="bold",
                  ha="center",
                  arrowprops=dict(arrowstyle="-|>", color="#06768a", lw=1.4))
    axL.set_title("Bridalveil Falls", fontsize=15, pad=8)
    axL.set_xticks([]); axL.set_yticks([])
    for spine in axL.spines.values():
        spine.set_edgecolor("#cccccc")

    # right panel: the cropped region
    axR.imshow(crop_frame)
    axR.set_title("the cropped region we use\n(216 × 88 pixels)",
                  fontsize=12.5, pad=8)
    axR.set_xticks([]); axR.set_yticks([])
    for spine in axR.spines.values():
        spine.set_edgecolor("#06d6f7"); spine.set_linewidth(2.2)

    fig.tight_layout()
    out = HERE / "runs" / "figure1_waterfall_and_crop.png"
    fig.savefig(out, dpi=170, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
