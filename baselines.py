"""Classical next-frame baselines: persistence, linear extrapolation, Farneback optical flow + warp."""
from __future__ import annotations

import cv2
import numpy as np


def _to_gray2d(img: np.ndarray) -> np.ndarray:
    """Return uint8 2D grayscale, regardless of input shape."""
    if img.ndim == 3 and img.shape[-1] == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.ndim == 3 and img.shape[-1] == 1:
        return img[..., 0]
    if img.ndim == 2:
        return img
    raise ValueError(f"unexpected image shape {img.shape}")


def predict_persistence(past: np.ndarray) -> np.ndarray:
    """Return last frame unchanged. past: (K, H, W, 3) uint8 -> (H, W, 3) uint8."""
    return past[-1].copy()


def predict_linear(past: np.ndarray) -> np.ndarray:
    """Linear extrapolation: 2*last - second_to_last (clipped to [0,255])."""
    last = past[-1].astype(np.float32)
    prev = past[-2].astype(np.float32)
    pred = 2.0 * last - prev
    return np.clip(pred, 0.0, 255.0).astype(np.uint8)


def predict_farneback(past: np.ndarray) -> np.ndarray:
    """Estimate optical flow on the last two frames, then warp the last frame forward by that flow."""
    last = past[-1]
    prev = past[-2]
    g_prev = _to_gray2d(prev)
    g_last = _to_gray2d(last)
    flow = cv2.calcOpticalFlowFarneback(
        g_prev, g_last, None,
        pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    return _warp(last, flow)


def _warp(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = (xx + flow[..., 0]).astype(np.float32)
    map_y = (yy + flow[..., 1]).astype(np.float32)
    if img.ndim == 3 and img.shape[-1] == 1:
        warped = cv2.remap(img[..., 0], map_x, map_y,
                           interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return warped[..., None]
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def estimate_analysis_velocity(past: np.ndarray, smooth_pairs: int = 4) -> np.ndarray:
    """Estimate a stable velocity field by averaging Farneback flows over the most
    recent `smooth_pairs` pairs of past frames. NWP analog: this is the 'analysis'
    velocity field produced by assimilating multiple recent observations.
    """
    n = len(past)
    pairs = max(1, min(smooth_pairs, n - 1))
    flows = []
    for i in range(n - 1 - pairs, n - 1):
        g0 = _to_gray2d(past[i])
        g1 = _to_gray2d(past[i + 1])
        flow = cv2.calcOpticalFlowFarneback(
            g0, g1, None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        flows.append(flow)
    return np.mean(np.stack(flows, axis=0), axis=0)


def rollout_physics_da(past: np.ndarray, R: int, smooth_pairs: int = 4) -> list[np.ndarray]:
    """Persistent-velocity advection from an averaged-flow analysis.

    NWP analog:
      - Analysis: average optical-flow estimates over the past K frames -> v_analysis.
      - Forecast: hold v_analysis fixed, advect the last observed frame forward
        semi-Lagrangianly each step. No new observations during rollout.
    """
    v = estimate_analysis_velocity(past, smooth_pairs=smooth_pairs)
    img = past[-1].copy()
    out = []
    for _ in range(R):
        img = _warp(img, v)
        out.append(img)
    return out


# ---------------------------------------------------------------------------
# Variational ("4D-Var-style") physics + DA baseline.
#
# Joint analysis: find velocity field(s) that simultaneously fit ALL past
# frame transitions, with a smoothness prior. Solved with autograd + bilinear
# differentiable warping (F.grid_sample). Optional linearly-time-evolving v.
# ---------------------------------------------------------------------------

import torch
import torch.nn.functional as TF


def _warp_torch(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """img: (B,C,H,W), flow: (B,2,H,W) where channel 0 = u (dx), 1 = v (dy)."""
    B, C, H, W = img.shape
    yy, xx = torch.meshgrid(
        torch.arange(H, device=img.device, dtype=img.dtype),
        torch.arange(W, device=img.device, dtype=img.dtype),
        indexing="ij",
    )
    base = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
    new_xy = base + flow
    nx = 2.0 * new_xy[:, 0] / max(W - 1, 1) - 1.0
    ny = 2.0 * new_xy[:, 1] / max(H - 1, 1) - 1.0
    grid = torch.stack([nx, ny], dim=-1)
    return TF.grid_sample(img, grid, mode="bilinear", padding_mode="reflection", align_corners=True)


def variational_analysis(past: np.ndarray, lambda_smooth: float = 0.02,
                         lambda_time: float = 0.02, time_evolve: bool = True,
                         n_iter: int = 250, lr: float = 0.08, device: str = "cuda"
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Joint multi-pair variational fit for v_0 and (optionally) dv/dt.

    Cost = (1/(K-1)) * Sum_{i=0..K-2} || warp(f_i, v(t_i)) - f_{i+1} ||_1
         + lambda_smooth * (|grad_x v_0|^2 + |grad_y v_0|^2)
         + lambda_time   * (|dv/dt|^2)        # if time_evolve

    Time index convention: t = K-1 is the most recent observed frame; v_0 = v(t = K-1).
    For pair (f_i, f_{i+1}), warp is by v(t_i) = v_0 + dv/dt * (t_i - (K-1)).

    past: (K, H, W, C) uint8.  Returns (v_0, dv/dt) each of shape (H, W, 2).
    """
    K, H, W, C = past.shape
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    frames = torch.from_numpy(past.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(dev)

    # Warm start v_0 from the averaged Farneback analysis (the cheap baseline).
    v0_init = estimate_analysis_velocity(past, smooth_pairs=K - 1)             # (H,W,2)
    v0 = torch.from_numpy(v0_init).permute(2, 0, 1).unsqueeze(0).to(dev).float().clone()
    v0.requires_grad_(True)
    params = [v0]
    if time_evolve:
        dvdt = torch.zeros_like(v0)
        dvdt.requires_grad_(True)
        params.append(dvdt)
    else:
        dvdt = None

    opt = torch.optim.Adam(params, lr=lr)
    times = torch.arange(K, device=dev, dtype=torch.float32) - (K - 1)        # t = -(K-1) .. 0
    for _ in range(n_iter):
        opt.zero_grad()
        loss_data = 0.0
        for i in range(K - 1):
            v_t = v0 if dvdt is None else (v0 + dvdt * times[i])
            f_warped = _warp_torch(frames[i:i+1], v_t)
            loss_data = loss_data + (f_warped - frames[i+1:i+2]).abs().mean()
        loss_data = loss_data / (K - 1)
        dvx = v0[:, :, :, 1:] - v0[:, :, :, :-1]
        dvy = v0[:, :, 1:, :] - v0[:, :, :-1, :]
        loss_smooth = (dvx ** 2).mean() + (dvy ** 2).mean()
        loss = loss_data + lambda_smooth * loss_smooth
        if dvdt is not None:
            loss = loss + lambda_time * (dvdt ** 2).mean()
        loss.backward()
        opt.step()

    v0_np = v0.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()
    dvdt_np = (dvdt.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()
               if dvdt is not None else np.zeros_like(v0_np))
    return v0_np, dvdt_np


def rollout_physics_4dvar(past: np.ndarray, R: int, time_evolve: bool = True,
                          lambda_smooth: float = 0.02, lambda_time: float = 0.02,
                          n_iter: int = 250) -> list[np.ndarray]:
    """4D-Var-style physics+DA rollout.

    Analysis: jointly solve for v_0 (and dv/dt if time_evolve) using the past K frames.
    Forecast: at rollout step k>=1, advect by v(k) = v_0 + dv/dt * k. Iterate.
    """
    v0, dvdt = variational_analysis(past, lambda_smooth=lambda_smooth,
                                     lambda_time=lambda_time, time_evolve=time_evolve,
                                     n_iter=n_iter)
    img = past[-1].copy()
    out = []
    for k in range(1, R + 1):
        v_now = v0 + dvdt * k
        img = _warp(img, v_now)
        out.append(img)
    return out


# ---------------------------------------------------------------------------
# Improved 4D-Var: per-pixel persistence-blend alpha(x,y), optional stochastic
# ensemble forecast.
# ---------------------------------------------------------------------------


def _warp_float(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Same as _warp but on float32 (no uint8 round-trip during rollout)."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = (xx + flow[..., 0]).astype(np.float32)
    map_y = (yy + flow[..., 1]).astype(np.float32)
    if img.ndim == 3 and img.shape[-1] == 1:
        warped = cv2.remap(img[..., 0].astype(np.float32), map_x, map_y,
                           interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return warped[..., None]
    return cv2.remap(img.astype(np.float32), map_x, map_y,
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def variational_analysis_trajectory(
    past: np.ndarray,
    lambda_smooth_v: float = 0.02,
    n_iter: int = 300, lr: float = 0.05, device: str = "cuda",
) -> np.ndarray:
    """True 4D-Var: fit v by forecasting from f_0 through the K-frame analysis window.

    Cost = (1/(K-1)) * Sum_{i=1..K-1} || forecast_to(t_i) - past[i] ||_1
         + lambda_smooth_v * ||grad v||^2

    where forecast_to(t_i) = warp(...warp(past[0], v)...) applied i times.
    Same forecast operator as rollout time -> v selected for trajectory stability.
    """
    K, H, W, C = past.shape
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    frames = torch.from_numpy(past.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(dev)
    v_init = estimate_analysis_velocity(past, smooth_pairs=K - 1)
    v = torch.from_numpy(v_init).permute(2, 0, 1).unsqueeze(0).to(dev).float().clone()
    v.requires_grad_(True)
    opt = torch.optim.Adam([v], lr=lr)
    for _ in range(n_iter):
        opt.zero_grad()
        f = frames[0:1]
        loss_data = 0.0
        for i in range(1, K):
            f = _warp_torch(f, v)
            loss_data = loss_data + (f - frames[i:i+1]).abs().mean()
        loss_data = loss_data / (K - 1)
        dvx = v[:, :, :, 1:] - v[:, :, :, :-1]
        dvy = v[:, :, 1:, :] - v[:, :, :-1, :]
        loss_smooth = (dvx ** 2).mean() + (dvy ** 2).mean()
        loss = loss_data + lambda_smooth_v * loss_smooth
        loss.backward()
        opt.step()
    return v.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()


def rollout_physics_4dvar_diffuse(past: np.ndarray, R: int,
                                    diff_sigma: float = 0.5,
                                    lambda_smooth: float = 0.02,
                                    n_iter: int = 250) -> list[np.ndarray]:
    """4D-Var (pair-fit static v) + per-step sub-grid Gaussian diffusion during forecast."""
    v0, _ = variational_analysis(past, lambda_smooth=lambda_smooth, time_evolve=False, n_iter=n_iter)
    img = past[-1].copy()
    out = []
    ksize = max(3, int(2 * round(2 * diff_sigma) + 1))
    for _ in range(R):
        img = _warp(img, v0)
        # apply isotropic diffusion (Gaussian blur). sigma is per-step; sub-grid mixing.
        if img.ndim == 3 and img.shape[-1] == 1:
            blurred = cv2.GaussianBlur(img[..., 0], (ksize, ksize), diff_sigma)
            img = blurred[..., None]
        else:
            img = cv2.GaussianBlur(img, (ksize, ksize), diff_sigma)
        out.append(img)
    return out


def variational_analysis_tv(
    past: np.ndarray,
    lambda_smooth: float = 0.05,
    n_iter: int = 250, lr: float = 0.05, device: str = "cuda",
) -> np.ndarray:
    """Same as variational_analysis but with TV (L1) smoothness on v.

    TV prior preserves discontinuities (e.g., cliff / falling water boundary)
    instead of smearing them like L2 smoothness does.
    """
    K, H, W, C = past.shape
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    frames = torch.from_numpy(past.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(dev)
    v0_init = estimate_analysis_velocity(past, smooth_pairs=K - 1)
    v = torch.from_numpy(v0_init).permute(2, 0, 1).unsqueeze(0).to(dev).float().clone()
    v.requires_grad_(True)
    opt = torch.optim.Adam([v], lr=lr)
    eps = 1e-6
    for _ in range(n_iter):
        opt.zero_grad()
        loss_data = 0.0
        for i in range(K - 1):
            f_warped = _warp_torch(frames[i:i+1], v)
            loss_data = loss_data + (f_warped - frames[i+1:i+2]).abs().mean()
        loss_data = loss_data / (K - 1)
        dvx = v[:, :, :, 1:] - v[:, :, :, :-1]
        dvy = v[:, :, 1:, :] - v[:, :, :-1, :]
        loss_tv = (dvx ** 2 + eps).sqrt().mean() + (dvy ** 2 + eps).sqrt().mean()
        loss = loss_data + lambda_smooth * loss_tv
        loss.backward()
        opt.step()
    return v.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()


def variational_analysis_multires(
    past: np.ndarray,
    lambda_smooth: float = 0.02,
    n_iter_per_level: int = 100,
    levels: tuple[int, ...] = (4, 2, 1),
    lr: float = 0.05,
    use_tv: bool = False,
    device: str = "cuda",
) -> np.ndarray:
    """Coarse-to-fine 4D-Var. Optimize v at progressively higher resolutions.

    levels: downsample factors, e.g. (4, 2, 1) means 1/4 res -> 1/2 res -> full res.
    Velocity is scaled by the level ratio when upsampling between levels.
    """
    K, H, W, C = past.shape
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    frames_full = torch.from_numpy(past.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(dev)

    v0_init = estimate_analysis_velocity(past, smooth_pairs=K - 1)
    eps = 1e-6
    v = None
    prev_level = None
    for level in levels:
        if level > 1:
            frames_d = TF.avg_pool2d(frames_full, kernel_size=level, stride=level)
        else:
            frames_d = frames_full
        Hd, Wd = frames_d.shape[-2], frames_d.shape[-1]

        if v is None:
            # Warm start from Farneback flow estimate, scaled to this resolution
            v0 = torch.from_numpy(v0_init).permute(2, 0, 1).unsqueeze(0).float().to(dev)
            if level > 1:
                v0 = TF.avg_pool2d(v0, kernel_size=level, stride=level)
            v = (v0 / level).clone()
        else:
            scale = prev_level / level
            v = TF.interpolate(v, size=(Hd, Wd), mode="bilinear", align_corners=False) * scale

        v = v.clone().detach()
        v.requires_grad_(True)
        opt = torch.optim.Adam([v], lr=lr)
        for _ in range(n_iter_per_level):
            opt.zero_grad()
            loss_data = 0.0
            for i in range(K - 1):
                f_warped = _warp_torch(frames_d[i:i+1], v)
                loss_data = loss_data + (f_warped - frames_d[i+1:i+2]).abs().mean()
            loss_data = loss_data / (K - 1)
            dvx = v[:, :, :, 1:] - v[:, :, :, :-1]
            dvy = v[:, :, 1:, :] - v[:, :, :-1, :]
            if use_tv:
                loss_smooth = (dvx ** 2 + eps).sqrt().mean() + (dvy ** 2 + eps).sqrt().mean()
            else:
                loss_smooth = (dvx ** 2).mean() + (dvy ** 2).mean()
            loss = loss_data + lambda_smooth * loss_smooth
            loss.backward()
            opt.step()
        prev_level = level

    return v.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()


def rollout_physics_4dvar_tv(past: np.ndarray, R: int,
                              lambda_smooth: float = 0.05, n_iter: int = 250) -> list[np.ndarray]:
    v = variational_analysis_tv(past, lambda_smooth=lambda_smooth, n_iter=n_iter)
    img = past[-1].copy()
    out = []
    for _ in range(R):
        img = _warp(img, v)
        out.append(img)
    return out


def rollout_physics_4dvar_multires(past: np.ndarray, R: int,
                                     lambda_smooth: float = 0.02,
                                     n_iter_per_level: int = 100,
                                     levels: tuple[int, ...] = (4, 2, 1),
                                     use_tv: bool = False) -> list[np.ndarray]:
    v = variational_analysis_multires(past, lambda_smooth=lambda_smooth,
                                       n_iter_per_level=n_iter_per_level,
                                       levels=levels, use_tv=use_tv)
    img = past[-1].copy()
    out = []
    for _ in range(R):
        img = _warp(img, v)
        out.append(img)
    return out


def rollout_physics_4dvar_longwindow(past_long: np.ndarray, R: int,
                                       lambda_smooth: float = 0.02,
                                       n_iter: int = 400) -> list[np.ndarray]:
    """4D-Var with a longer analysis window (more past frames -> better-conditioned v).

    past_long: (K_long, H, W, C). Forecast still starts from past_long[-1].
    """
    v0, _ = variational_analysis(past_long, lambda_smooth=lambda_smooth, time_evolve=False, n_iter=n_iter)
    img = past_long[-1].copy()
    out = []
    for _ in range(R):
        img = _warp(img, v0)
        out.append(img)
    return out


def _flow_consistency_alpha(past: np.ndarray, sigma_scale: float = 1.5) -> np.ndarray:
    """Per-pixel persistence-weight from pairwise flow disagreement.

    Compute Farneback flow on each consecutive pair; disagreement (std over pairs)
    indicates chaotic regions where pure advection generalises poorly. Map
    disagreement -> alpha in [0, 1] via a soft sigmoid.
    """
    n = len(past)
    flows = []
    for i in range(n - 1):
        g0 = _to_gray2d(past[i])
        g1 = _to_gray2d(past[i + 1])
        flow = cv2.calcOpticalFlowFarneback(
            g0, g1, None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        flows.append(flow)
    flows = np.stack(flows, axis=0)                                # (n-1, H, W, 2)
    # disagreement = mean over 2 components of std across pair index
    disagreement = flows.std(axis=0).mean(axis=-1)                  # (H, W)
    # normalize to [0, 1] via soft tanh of (disagreement / sigma_scale)
    alpha = np.tanh(disagreement / max(sigma_scale, 1e-6))
    return alpha.astype(np.float32)


def rollout_physics_4dvar_consistency(past: np.ndarray, R: int,
                                        lambda_smooth: float = 0.02,
                                        n_iter: int = 250,
                                        sigma_scale: float = 1.5) -> list[np.ndarray]:
    """Pair-fit 4D-Var v + data-driven persistence-blend alpha from flow consistency.

    No fittable alpha -> no overfitting. alpha(x,y) is high where past flow estimates
    disagree (chaotic region), low where they agree (coherent advection).
    """
    v0, _ = variational_analysis(past, lambda_smooth=lambda_smooth, time_evolve=False, n_iter=n_iter)
    alpha = _flow_consistency_alpha(past, sigma_scale=sigma_scale)
    a3 = alpha[..., None]
    img_f = past[-1].astype(np.float32) / 255.0
    out = []
    for _ in range(R):
        warped = _warp_float(img_f, v0)
        img_f = (1.0 - a3) * warped + a3 * img_f
        out.append((np.clip(img_f * 255.0, 0, 255)).astype(np.uint8))
    return out


def rollout_physics_4dvar_traj(past: np.ndarray, R: int,
                                lambda_smooth_v: float = 0.02,
                                n_iter: int = 300) -> list[np.ndarray]:
    """4D-Var with trajectory-fitting analysis. Static v during forecast."""
    v = variational_analysis_trajectory(past, lambda_smooth_v=lambda_smooth_v, n_iter=n_iter)
    img = past[-1].copy()
    out = []
    for _ in range(R):
        img = _warp(img, v)
        out.append(img)
    return out


def variational_analysis_v2(
    past: np.ndarray,
    lambda_smooth_v: float = 0.02,
    lambda_smooth_a: float = 0.05,
    n_iter: int = 300, lr: float = 0.05, device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Joint analysis for v(x,y) AND per-pixel persistence blend alpha(x,y).

    Forecast operator:
        f_{t+1} = (1 - alpha) * warp(f_t, v) + alpha * f_t

    alpha in [0, 1] (per-pixel via sigmoid). alpha=0: pure advection. alpha=1: persistence.
    Cost: Sum_i ||f_pred_{i+1} - f_{i+1}||_1
        + lambda_smooth_v * (|grad_x v|^2 + |grad_y v|^2)
        + lambda_smooth_a * (|grad_x alpha|^2 + |grad_y alpha|^2)
    """
    K, H, W, C = past.shape
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    frames = torch.from_numpy(past.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(dev)

    v0_init = estimate_analysis_velocity(past, smooth_pairs=K - 1)
    v = torch.from_numpy(v0_init).permute(2, 0, 1).unsqueeze(0).to(dev).float().clone()
    v.requires_grad_(True)
    # alpha logit: sigmoid(-2.2) ~ 0.10  -> start near pure-advection prior
    a_logit = torch.full((1, 1, H, W), -2.2, device=dev, dtype=torch.float32).clone()
    a_logit.requires_grad_(True)

    opt = torch.optim.Adam([v, a_logit], lr=lr)
    for _ in range(n_iter):
        opt.zero_grad()
        alpha = torch.sigmoid(a_logit)
        loss_data = 0.0
        for i in range(K - 1):
            warped = _warp_torch(frames[i:i+1], v)
            pred = (1 - alpha) * warped + alpha * frames[i:i+1]
            loss_data = loss_data + (pred - frames[i+1:i+2]).abs().mean()
        loss_data = loss_data / (K - 1)
        dvx = v[:, :, :, 1:] - v[:, :, :, :-1]
        dvy = v[:, :, 1:, :] - v[:, :, :-1, :]
        loss_v = (dvx ** 2).mean() + (dvy ** 2).mean()
        dax = a_logit[:, :, :, 1:] - a_logit[:, :, :, :-1]
        day = a_logit[:, :, 1:, :] - a_logit[:, :, :-1, :]
        loss_a = (dax ** 2).mean() + (day ** 2).mean()
        loss = loss_data + lambda_smooth_v * loss_v + lambda_smooth_a * loss_a
        loss.backward()
        opt.step()

    v_np = v.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()
    a_np = torch.sigmoid(a_logit).detach().squeeze().cpu().numpy()
    return v_np, a_np


def rollout_physics_4dvar_v2(
    past: np.ndarray, R: int,
    lambda_smooth_v: float = 0.02, lambda_smooth_a: float = 0.05,
    n_iter: int = 300, ensemble: int = 0, noise_std: float = 0.15,
    seed: int = 0,
) -> list[np.ndarray]:
    """Improved 4D-Var: per-pixel alpha blend + optional stochastic ensemble.

    ensemble=0 -> deterministic single-trajectory forecast.
    ensemble=M>0 -> M trajectories with v perturbed by N(0, noise_std**2) per step,
                    return ensemble mean (calibrates against unresolved chaos).
    """
    v, alpha = variational_analysis_v2(past, lambda_smooth_v=lambda_smooth_v,
                                       lambda_smooth_a=lambda_smooth_a, n_iter=n_iter)
    a3 = alpha[..., None]  # (H, W, 1) for broadcast over channel
    last_f = past[-1].astype(np.float32) / 255.0

    def single_trajectory(rng: np.random.Generator) -> list[np.ndarray]:
        img = last_f.copy()
        traj = []
        for _ in range(R):
            v_step = v + (rng.standard_normal(v.shape).astype(np.float32) * noise_std
                          if ensemble > 0 else 0.0)
            warped = _warp_float(img, v_step)
            img = (1 - a3) * warped + a3 * img
            traj.append(img.copy())
        return traj

    if ensemble == 0:
        traj = single_trajectory(np.random.default_rng(seed))
        out = [(np.clip(f * 255.0, 0, 255)).astype(np.uint8) for f in traj]
        return out
    else:
        master_rng = np.random.default_rng(seed)
        agg = [np.zeros_like(last_f) for _ in range(R)]
        for m in range(ensemble):
            sub_rng = np.random.default_rng(master_rng.integers(0, 2**31))
            traj = single_trajectory(sub_rng)
            for t, f in enumerate(traj):
                agg[t] += f
        agg = [(a / ensemble) for a in agg]
        out = [(np.clip(f * 255.0, 0, 255)).astype(np.uint8) for f in agg]
        return out
