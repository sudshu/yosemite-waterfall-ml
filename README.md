# yosemite-waterfall-ml

Autoregressive next-frame prediction on a 60-second cell-phone clip of
Bridalveil Falls (Yosemite), comparing a small Swin-UNet against a
variational (4D-Var-style) physics baseline. Code accompanying the blog
post:

> **"I went to Yosemite. Then I made ML and 4D-Var fight over a waterfall."**
> [https://sudshu.github.io/](https://sudshu.github.io/)

## What's here

| file                              | purpose                                                              |
| --------------------------------- | -------------------------------------------------------------------- |
| `data.py`                         | frame dataset (sliding window, augmentations, train/val/test splits) |
| `extract_frames.py`               | decode MOV → 192×320 RGB numpy cache                                 |
| `find_waterfall_bbox.py`          | locate the falling-water region from temporal-std map                |
| `stabilize_frames.py`             | phase-correlation alignment for camera shake                         |
| `make_grayscale.py`               | RGB → grayscale cache                                                |
| `renormalize_frames.py`           | per-pixel contrast stretch (used in one ablation)                    |
| `model.py`                        | ResidualFrameUNet (CNN baseline)                                     |
| `model_swin.py`                   | Swin-UNet (the main ML model)                                        |
| `model_vit.py`                    | Vision Transformer ablation                                          |
| `model_fno.py`                    | Fourier Neural Operator ablation                                     |
| `baselines.py`                    | persistence / linear / Farneback flow / 4D-Var variants              |
| `train_rollout.py`                | rollout-aware training with curriculum R=1→2→4                       |
| `rollout_eval.py`                 | autoregressive rollout evaluator (ML + all physics baselines)        |
| `data_scaling_sweep.py`           | retrain Swin at several training-set sizes                           |
| `sweep_4dvar_window.py`           | sweep 4D-Var analysis-window size K                                  |
| `sweep_4dvar_variants_nwp.py`     | TV / multi-incremental / combined 4D-Var variants                    |
| `plot_*.py`                       | all figure-generating scripts for the blog post                      |
| `animate*.py`                     | render side-by-side MP4 / GIF rollout animations                     |

## Quickstart

```bash
conda env create -f environment.yml   # or: pip install -r requirements.txt
conda activate ml-wind-pblh

# expects yosemite_bridal.MOV in ../transfer_data/ -- ask the author for it
python extract_frames.py
python find_waterfall_bbox.py --manual 25 245 42 132
python stabilize_frames.py
python make_grayscale.py            # adapt source path to point at the stabilised crop

# train the headline Swin model (~1 hour on a single A10G)
python train_rollout.py \
  --frames cache/frames_waterfall_stab_gray.npy \
  --k 5 --epochs 60 --schedule "0:1,15:2,30:4" --R-max 4 \
  --base 48 --batch-size 8 --num-workers 4 \
  --model swin --temporal-context

# 60-step rollout against the 4D-Var baseline
python rollout_eval.py \
  --frames cache/frames_waterfall_stab_gray.npy \
  --rollout-run runs/<your_run> --R-eval 60 --stride 4 \
  --methods ml_rollout,physics_4dvar
```

## Reproducing the blog figures

```bash
# data-scaling experiment (~1 hour each seed)
python data_scaling_sweep.py --sizes 50 100 200 400 700 1090 --gpu 0
python plot_data_scaling.py

# 4D-Var-vs-data sensitivity
python sweep_4dvar_window.py --Ks 5 10 15 20 30 50 100 200
python plot_data_sensitivity_combined.py

# NWP-style 4D-Var variants
python sweep_4dvar_variants_nwp.py
python plot_4dvar_nwp_variants.py
```

## Data

The 40-MB source MOV is not in this repo. Please email me for a copy, or
substitute your own clip — anything 30+ seconds at 30 fps of a roughly
stationary turbulent flow should work with minor crop adjustments.

## License

MIT (see `LICENSE`).
