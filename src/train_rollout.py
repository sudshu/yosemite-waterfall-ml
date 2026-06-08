"""Train ResidualFrameUNet with autoregressive-rollout supervision.

Curriculum: rollout_steps R increases over training (default schedule 1->2->4).
Loss = mean L1 across R rollout deltas. Gradients flow through the rollout chain
so the model is graded on stability under its own predictions.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import FramePredictionDataset, load_frames, make_splits
from device_utils import resolve_device
from model import ResidualFrameUNet
from model_swin import SwinUNet
from model_vit import ViTUNet
from model_fno import FNOUNet


class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {n: p.detach().clone()
                       for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                p.data.copy_(self.shadow[n])

    def state_dict(self) -> dict:
        return {n: t.detach().clone() for n, t in self.shadow.items()}


def parse_schedule(s: str) -> list[tuple[int, int]]:
    """Schedule like '0:1,10:2,20:4' -> [(0,1),(10,2),(20,4)]."""
    out = []
    for chunk in s.split(","):
        ep, r = chunk.split(":")
        out.append((int(ep), int(r)))
    return sorted(out)


def current_R(schedule: list[tuple[int, int]], epoch: int) -> int:
    r = schedule[0][1]
    for ep, val in schedule:
        if epoch >= ep:
            r = val
    return r


def rollout_loss(model: torch.nn.Module, past: torch.Tensor, targets: torch.Tensor,
                 R: int, sigma_weight: torch.Tensor | None = None
                 ) -> tuple[torch.Tensor, list[float]]:
    """past: (B, K, C, H, W). targets: (B, R_max, C, H, W) -> use first R.

    Loss per step:
      sigma_weight None : L1(delta_pred, delta_true)                       (deterministic)
                          Gaussian NLL (probabilistic)
      sigma_weight set  : mean(|delta_pred-delta_true| * sigma_weight)     (deterministic-only)

    sigma_weight is a (1, C, H, W) per-pixel weight, expected to have spatial
    mean = 1 so the average loss magnitude is unchanged.
    """
    is_prob = bool(getattr(model, "probabilistic", False))
    rolling = past
    step_losses = []
    per_step = []
    for step in range(R):
        if is_prob:
            delta, log_var = model.predict_dist(rolling)
        else:
            delta = model(rolling)
            log_var = None
        last = rolling[:, -1]
        pred_frame = (last + delta).clamp(0, 1)
        target_frame = targets[:, step]
        target_delta = target_frame - last
        if is_prob:
            log_var = log_var.clamp(min=-8.0, max=4.0)
            sq = (delta - target_delta) ** 2
            nll = 0.5 * sq * torch.exp(-log_var) + 0.5 * log_var
            loss = nll.mean()
            per_step.append(F.l1_loss(delta, target_delta).detach().item())
        elif sigma_weight is not None:
            err = (delta - target_delta).abs()
            loss = (err * sigma_weight).mean()
            # Track plain (unweighted) L1 too for monitoring across runs.
            per_step.append(F.l1_loss(delta, target_delta).detach().item())
        else:
            loss = F.l1_loss(delta, target_delta)
            per_step.append(loss.detach().item())
        step_losses.append(loss)
        rolling = torch.cat([rolling[:, 1:], pred_frame.unsqueeze(1)], dim=1)
    return torch.stack(step_losses).mean(), per_step


@torch.no_grad()
def val_rollout_loss(model: torch.nn.Module, past: torch.Tensor, targets: torch.Tensor,
                     R: int) -> tuple[float, list[float]]:
    """Always reports plain L1 on the delta -- comparable across deterministic/probabilistic."""
    rolling = past
    step_losses = []
    for step in range(R):
        delta = model(rolling)
        last = rolling[:, -1]
        pred_frame = (last + delta).clamp(0, 1)
        target_frame = targets[:, step]
        target_delta = target_frame - last
        step_losses.append(F.l1_loss(delta, target_delta).item())
        rolling = torch.cat([rolling[:, 1:], pred_frame.unsqueeze(1)], dim=1)
    return float(np.mean(step_losses)), step_losses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, default=Path(__file__).parent / "cache" / "frames_waterfall.npy")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto",
                    help="'auto' picks mps (Apple Silicon) > cuda > cpu; or pass 'cuda', 'cuda:0', 'mps', 'cpu'.")
    ap.add_argument("--schedule", type=str, default="0:1,15:2,30:4",
                    help="comma-separated epoch:R milestones")
    ap.add_argument("--R-max", type=int, default=4)
    ap.add_argument("--temporal-context", action="store_true",
                    help="Augment input with explicit pairwise frame differences (K-1 extra channels of 3).")
    ap.add_argument("--model", choices=["unet", "swin", "vit", "fno"], default="unet")
    ap.add_argument("--temporal-attention", action="store_true",
                    help="Swin only: enable per-(H,W) temporal attention block over the K input frames.")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="EMA decay (e.g. 0.999). 0 disables EMA.")
    ap.add_argument("--probabilistic", action="store_true",
                    help="Probabilistic head: predict per-pixel (mean, log-variance) and train with Gaussian NLL.")
    ap.add_argument("--sigma-weighted-loss", action="store_true",
                    help="Weight L1 loss per-pixel by sigma map (normalised to spatial mean 1).")
    ap.add_argument("--train-size", type=int, default=-1,
                    help="Subsample training set to N samples (random with --train-seed). -1 = full.")
    ap.add_argument("--train-seed", type=int, default=42,
                    help="Seed for random training subsampling.")
    args = ap.parse_args()

    schedule = parse_schedule(args.schedule)
    print(f"rollout schedule: {schedule}  R_max={args.R_max}")

    if args.run_dir is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        args.run_dir = Path(__file__).parent / "runs" / f"{ts}_rollout_unet"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run_dir: {args.run_dir}")

    frames = load_frames(args.frames)
    splits = make_splits(len(frames), args.k, rollout_steps=args.R_max)
    print(f"frames: {len(frames)}  train/val/test = {len(splits.train)}/{len(splits.val)}/{len(splits.test)}")

    train_indices = splits.train
    if 0 < args.train_size < len(splits.train):
        rng = np.random.default_rng(args.train_seed)
        chosen = rng.choice(splits.train, size=args.train_size, replace=False)
        train_indices = np.sort(chosen)
        print(f"train subsample: {args.train_size}/{len(splits.train)} (seed={args.train_seed})")
    train_ds = FramePredictionDataset(frames, train_indices, k=args.k,
                                       rollout_steps=args.R_max, augment=True)
    val_ds = FramePredictionDataset(frames, splits.val, k=args.k,
                                     rollout_steps=args.R_max, augment=False)
    device = resolve_device(args.device)
    # pin_memory is only useful on CUDA; on MPS/CPU it triggers warnings and no speedup.
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=pin, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=pin)
    channels = int(frames.shape[-1])
    if args.model == "unet":
        model = ResidualFrameUNet(k=args.k, base=args.base, predict_delta=True,
                                   temporal_context=args.temporal_context,
                                   channels=channels).to(device)
    elif args.model == "swin":
        model = SwinUNet(k=args.k, base=args.base, predict_delta=True,
                         temporal_context=args.temporal_context,
                         temporal_attention=args.temporal_attention,
                         probabilistic=args.probabilistic,
                         channels=channels).to(device)
    elif args.model == "vit":
        H, W = int(frames.shape[1]), int(frames.shape[2])
        model = ViTUNet(k=args.k, base=args.base, predict_delta=True,
                        temporal_context=args.temporal_context,
                        channels=channels, img_size=(H, W)).to(device)
    elif args.model == "fno":
        model = FNOUNet(k=args.k, base=args.base, predict_delta=True,
                        temporal_context=args.temporal_context,
                        channels=channels).to(device)
    else:
        raise SystemExit(f"unknown model: {args.model}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={args.model}  params: {n_params/1e6:.2f}M  device: {device}  channels={channels}  "
          f"predict_delta=True temporal_context={args.temporal_context} "
          f"temporal_attention={args.temporal_attention}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ema = EMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    print(f"EMA: {'on (decay='+str(args.ema_decay)+')' if ema is not None else 'off'}")

    sigma_weight = None
    if args.sigma_weighted_loss:
        train_arr = frames[: int(0.6 * len(frames))].astype(np.float32) / 255.0
        sigma_map = train_arr.std(axis=0)                                       # (H, W, C)
        sigma_q90 = float(np.quantile(sigma_map, 0.90))
        w_raw = np.clip(sigma_map / max(sigma_q90, 1e-6), 0.0, 1.0)
        w = w_raw / max(w_raw.mean(), 1e-6)
        sigma_weight = torch.from_numpy(w).float().permute(2, 0, 1).unsqueeze(0).to(device)
        print(f"sigma-weighted L1 loss: weight shape={tuple(sigma_weight.shape)}, "
              f"min={w.min():.3f}, mean={w.mean():.3f}, max={w.max():.3f}")

    history = []
    best_val = float("inf")
    best_path = args.run_dir / "best.pt"

    for epoch in range(args.epochs):
        R = current_R(schedule, epoch)
        model.train()
        train_l1 = 0.0; n_train = 0
        per_step_train = np.zeros(R)
        t0 = time.time()
        for past, targets in train_dl:
            past = past.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            opt.zero_grad()
            loss, per_step = rollout_loss(model, past, targets, R, sigma_weight=sigma_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            train_l1 += loss.item() * past.size(0)
            n_train += past.size(0)
            per_step_train += np.array(per_step) * past.size(0)
        sched.step()
        train_l1 /= max(n_train, 1)
        per_step_train /= max(n_train, 1)

        # If EMA, evaluate the EMA-shadowed weights (not the raw weights).
        if ema is not None:
            saved = {n: p.detach().clone() for n, p in model.named_parameters()}
            ema.copy_to(model)
        model.eval()
        val_l1 = 0.0; n_val = 0
        per_step_val = np.zeros(R)
        for past, targets in val_dl:
            past = past.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            v, ps = val_rollout_loss(model, past, targets, R)
            val_l1 += v * past.size(0)
            n_val += past.size(0)
            per_step_val += np.array(ps) * past.size(0)
        if ema is not None:
            for n, p in model.named_parameters():
                if n in saved:
                    p.data.copy_(saved[n])
        val_l1 /= max(n_val, 1)
        per_step_val /= max(n_val, 1)
        dt = time.time() - t0

        row = {"epoch": epoch, "R": R,
               "train_l1": train_l1, "val_l1": val_l1,
               "per_step_train": per_step_train.tolist(),
               "per_step_val": per_step_val.tolist(),
               "time_s": dt}
        history.append(row)
        print(f"[ep {epoch:02d}] R={R}  train={train_l1:.5f}  val={val_l1:.5f}  "
              f"val_per_step={[f'{x:.4f}' for x in per_step_val]}  ({dt:.1f}s)")

        # When EMA is on, save EMA weights as the main "model" entry. We need to
        # preserve buffers (e.g. relative-position-index lookup), so start from the
        # raw model state_dict and overwrite the parameter slots with EMA values.
        if ema is not None:
            ckpt_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            for n, t in ema.shadow.items():
                ckpt_state[n] = t.detach().clone()
        else:
            ckpt_state = model.state_dict()
        ckpt_meta = {"model": ckpt_state, "k": args.k, "base": args.base,
                     "epoch": epoch, "predict_delta": True, "R": R,
                     "temporal_context": args.temporal_context, "channels": channels,
                     "model_type": args.model,
                     "temporal_attention": args.temporal_attention,
                     "ema_decay": args.ema_decay,
                     "probabilistic": args.probabilistic,
                     "sigma_weighted_loss": args.sigma_weighted_loss,
                     "train_size": args.train_size,
                     "train_seed": args.train_seed}
        if R == args.R_max and val_l1 < best_val:
            best_val = val_l1
            torch.save(ckpt_meta, best_path)
        torch.save(ckpt_meta, args.run_dir / "last.pt")

    (args.run_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    print(f"done. best val_l1={best_val:.5f}  -> {best_path}")


if __name__ == "__main__":
    main()
