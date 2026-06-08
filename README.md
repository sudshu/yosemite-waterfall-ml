# yosemite-waterfall-ml

Autoregressive next-frame prediction on a 60-second cell-phone clip of
Bridalveil Falls (Yosemite, USA), comparing a small Swin-UNet against a
variational (4D-Var-style) physics baseline.

Companion to the blog post:

> *Yosemite, a Waterfall, and the Data Threshold Between ML and Physics.*
> [sudshu.github.io](https://sudshu.github.io/)

## TL;DR

We frame next-frame prediction as a tiny benchmark of "ML versus physics on
chaotic fluid imagery." The neural network overtakes the physics model at the
1-second forecast lead — but only when trained on at least ~300 frames
(~10 seconds) of video. With less data, the physics model wins. The post
walks through the data-scaling crossover; this repo has the code.

## Repository layout

```
yosemite-waterfall-ml/
├── README.md                   # this file
├── LICENSE                     # MIT
├── requirements.txt
├── data/
│   ├── README.md
│   └── yosemite_bridal.MOV     # the 60-second source clip (~40 MB)
└── src/                        # all Python source
    │
    ├── data.py                          # frame dataset + train/val/test splits
    │
    │   --- preprocessing pipeline ---
    ├── extract_frames.py                # MOV   -> cache/frames_192x320.npy
    ├── find_waterfall_bbox.py           # find / set the 216×88 crop region
    ├── stabilize_frames.py              # phase-correlation camera-shake removal
    ├── make_grayscale.py                # RGB    -> single-channel grayscale
    ├── renormalize_frames.py            # per-pixel anomaly normalisation (ablation)
    ├── encode_mp4.py                    # numpy frames -> mp4 (for cropped clips)
    │
    │   --- models ---
    ├── model.py                         # CNN ResidualFrameUNet (baseline)
    ├── model_swin.py                    # Swin-UNet (the main ML model)
    ├── model_vit.py                     # Vision Transformer ablation
    ├── model_fno.py                     # Fourier Neural Operator ablation
    │
    │   --- physics baselines ---
    ├── baselines.py                     # persistence / linear / Farneback flow / 4D-Var
    │                                    #     (incl. TV / multi-incremental variants)
    │
    │   --- training + evaluation ---
    ├── train_rollout.py                 # rollout-aware training entrypoint
    ├── rollout_eval.py                  # autoregressive rollout evaluator
    ├── evaluate.py                      # single-step eval (older)
    │
    │   --- experiments ---
    ├── data_scaling_sweep.py            # retrain Swin at several training sizes
    ├── sweep_4dvar_window.py            # sweep 4D-Var analysis-window length K
    ├── sweep_4dvar_variants_nwp.py      # TV / multi-incremental / combined
    │
    │   --- figure generation ---
    ├── plot_figure1.py                  # full frame + cropped region
    ├── plot_headline_playful.py         # data-scaling crossover plot
    ├── plot_data_sensitivity.py         # ML vs 4D-Var side by side
    ├── plot_data_sensitivity_combined.py# combined single-panel version
    ├── plot_data_scaling.py             # 3-panel detail
    ├── plot_headline_clean.py           # clean single-panel
    ├── plot_4dvar_nwp_variants.py       # NWP-tweaks bar chart
    │
    │   --- animations ---
    ├── animate.py                       # single-method rollout
    ├── animate_compare.py               # ML vs physics 5-panel
    └── animate_compare_bars.py          # 5-panel + error-evolution bars
```

## The ML model

A small **Swin-UNet** (1.67 M parameters at `base=48`). It takes the last
**K = 5 frames** and the K−1 = 4 pairwise difference frames as input
channels, runs them through a 3-level hierarchical encoder of shifted-window
self-attention blocks, then a U-Net-style decoder with skip connections,
and predicts the **residual change** Δ over the most recent frame.

Architecture sketch:

```
Input (B, K=5, 1, H=216, W=88)
   │
   │  reshape: stack frames + pairwise diffs along channel dim
   │  -> (B, 9, 216, 88)        [K=5 frames * 1 ch + (K-1)=4 diff frames * 1 ch]
   ▼
3×3 Conv stem                     (B, 48, 216, 88)
   │
   │  -------- Encoder --------
   ▼
[Swin block × 2,  window 8x8]     (B, 48, 216, 88)
   │  patch merge ↓2 + linear
   ▼
[Swin block × 2,  window 4x4]     (B, 96, 108, 44)
   │  patch merge ↓2 + linear
   ▼
[Swin block × 2,  window 2x2]     (B, 192, 54, 22)     ← bottleneck
   │
   │  -------- Decoder --------
   │  (each up-step has a skip from the matching encoder level)
   ▼
patch expand ↑2 + Swin × 2        (B, 96, 108, 44)
   │
   ▼
patch expand ↑2 + Swin × 2        (B, 48, 216, 88)
   │
   ▼
1×1 Conv head                     (B, 1, 216, 88)
   │
   │  Δ  =  predicted residual
   ▼
f̂(t+1) = clamp( f(t) + Δ ,  0,  1)
```

Why predict Δ rather than f̂(t+1) directly: most of the next frame is
identical to the current one, so the residual signal is concentrated where
motion actually happens and is much easier for the network to learn.

## Training objective

The network produces a one-frame delta Δ̂. Given the *true* delta
Δ = f(t+1) − f(t) (in grayscale, normalised to [0, 1]), the per-step loss
is plain L1:

```
ℒ_step(Δ̂, Δ) = mean over pixels of  | Δ̂ − Δ |
```

To keep the model stable when its *own predictions* are fed back as input
during rollout, training is **autoregressive with a curriculum**. We unroll
R steps, gradients flow through the chain, and R grows over training:

```
for epoch in 0..epochs:
    R = 1 if epoch < 15
        2 if epoch < 30
        4 otherwise

    for each minibatch (past, future):
        rolling = past
        loss_per_step = []
        for step in 0..R-1:
            Δ̂        = swin_unet(rolling)
            f̂        = clamp(rolling[-1] + Δ̂, 0, 1)
            target_Δ = future[step] - rolling[-1]
            loss_per_step.append(L1(Δ̂, target_Δ))
            rolling   = concat(rolling[1:], f̂)       # slide window
        loss = mean(loss_per_step)
        loss.backward()
```

Optimizer: AdamW, lr = 2e-4, cosine schedule, gradient clipping at 1.0.

## The physics baseline (4D-Var)

A variational data assimilation in the optical-flow / advection family.
Given the past K = 5 frames f₀ … f_{K−1}, find a single static velocity
field **v(x, y)** that best explains the K−1 observed transitions, with a
smoothness prior:

```
                       K-2
J(v)  =  λ_data  ·  Σ        ‖ warp(f_i, v) − f_{i+1} ‖₁          ← data fit
                      i=0
                                                                  +  λ_smooth · ( ‖ ∂v/∂x ‖² + ‖ ∂v/∂y ‖² )   ← smoothness prior
```

Implementation:

1. **Warm start**: initialize `v` with the average Farneback dense optical
   flow over the K−1 frame pairs.
2. **Refine**: 250 steps of Adam on `J(v)`, with bilinear
   `torch.nn.functional.grid_sample` providing a differentiable warp.
3. **Forecast**: at rollout step `r`, push the current frame forward by
   `v` once more:

```
f̂(t + r + 1)  =  warp( f̂(t + r), v )
```

Same `v` for every step — the forecast is *persistent-velocity advection*
from the assimilated analysis. No new observations enter the forecast loop.

Optional variants implemented in `src/baselines.py`:

- **TV regularization** (`rollout_physics_4dvar_tv`) — replaces L2
  smoothness with TV (∝ ‖∇v‖₁) for edge preservation.
- **Multi-incremental** (`rollout_physics_4dvar_multires`) — solve at 1/4,
  then 1/2, then full resolution to escape shallow local minima. Standard
  in operational NWP.
- **Long-window** (`rollout_physics_4dvar_longwindow`) — assimilate more
  past frames (up to K = 200) into the analysis.

The combined NWP-style optimisation gets the physics floor down to L1 ≈
7.32 at the 1-second forecast lead; the ML model at full data reaches L1 ≈
6.29 (about 14 % better).

## Quickstart

```bash
# install
pip install -r requirements.txt

# preprocess the clip (creates cache/frames_*.npy)
cd src
python extract_frames.py                          # decode MOV   -> frames_192x320.npy
python stabilize_frames.py                        # camera-shake -> frames_192x320_stab.npy
python find_waterfall_bbox.py --manual 25 245 42 132 \
    --src-name frames_192x320_stab.npy \
    --out-name frames_waterfall_stab.npy          # crop 216x88  -> frames_waterfall_stab.npy
python make_grayscale.py \
    --src-name frames_waterfall_stab.npy \
    --out-name frames_waterfall_stab_gray.npy     # to grayscale -> frames_waterfall_stab_gray.npy

# train the Swin-UNet (~1 hour on a single A10G)
python train_rollout.py \
  --frames cache/frames_waterfall_stab_gray.npy \
  --k 5 --epochs 60 --schedule "0:1,15:2,30:4" --R-max 4 \
  --base 48 --batch-size 8 --num-workers 4 \
  --model swin --temporal-context

# 60-step autoregressive rollout vs physics
python rollout_eval.py \
  --frames cache/frames_waterfall_stab_gray.npy \
  --rollout-run runs/<your_run> --R-eval 60 --stride 4 \
  --methods ml_rollout,physics_4dvar
```

### Hardware (NVIDIA CUDA, Apple Silicon MPS, or CPU)

All scripts default to `--device auto`, which picks the best available
backend on the current machine:

| Machine                          | Auto-detected device | Notes                                                                 |
| -------------------------------- | -------------------- | --------------------------------------------------------------------- |
| NVIDIA GPU + CUDA-built PyTorch  | `cuda`               | Original target. ~1 hour training on a single A10G/24 GB.             |
| Apple Silicon Mac (M1/M2/M3/M4)  | `mps`                | Slower than CUDA; expect 3–6× longer training. Use `--batch-size 4`.  |
| Anything else                    | `cpu`                | Works but slow; mostly useful for small smoke tests.                  |

You can also force a specific backend by passing
`--device cuda` / `--device mps` / `--device cpu` to any script.

On a Mac, install PyTorch with MPS support (Python 3.10+, recommended
PyTorch 2.0 or newer):

```bash
pip install --upgrade torch torchvision
pip install -r requirements.txt
brew install ffmpeg            # needed by extract_frames.py
```

Then run the same commands above — they will auto-select `mps`.

## Reproducing the blog figures

```bash
cd src

# Figure 1: waterfall + crop region
python plot_figure1.py

# Data-scaling sweep (~1 hour per seed)
python data_scaling_sweep.py --sizes 50 100 200 400 700 1090 --gpu 0
python plot_headline_playful.py

# 4D-Var analysis-window sweep
python sweep_4dvar_window.py --Ks 5 10 15 20 30 50 100 200
python plot_data_sensitivity_combined.py

# NWP-style 4D-Var variants
python sweep_4dvar_variants_nwp.py
python plot_4dvar_nwp_variants.py
```

## Data

The 40-MB source clip (`data/yosemite_bridal.MOV`) ships with the repo so
the whole experiment is self-contained. You can substitute your own video —
anything 30+ seconds at 30 fps of a roughly stationary turbulent flow
should work with minor crop adjustments.

## License

MIT (see `LICENSE`).
