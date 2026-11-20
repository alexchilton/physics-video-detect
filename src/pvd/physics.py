"""Physics statistics of a 2D velocity field sequence.

All functions take flow in the package convention (see flow.py): (T,H,W,2), u right, v DOWN.
Derivatives use np.gradient (central differences, unit pixel spacing).

Sign convention for vorticity: we flip v to a y-UP frame first, so a field that rotates
counter-clockwise *on screen* has positive vorticity, as in a textbook.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

# ---------------------------------------------------------------- derivatives


def vorticity(flow: np.ndarray) -> np.ndarray:
    """omega = dv/dx - du/dy in a y-up frame. flow (...,H,W,2) -> (...,H,W)."""
    u, v_up = flow[..., 0], -flow[..., 1]
    # y-up: increasing row index means DEcreasing y, so d/dy = -d/drow
    dv_dx = np.gradient(v_up, axis=-1)
    du_dy = -np.gradient(u, axis=-2)
    return dv_dx - du_dy


def divergence(flow: np.ndarray) -> np.ndarray:
    """div = du/dx + dv/dy (frame-independent sign). flow (...,H,W,2) -> (...,H,W)."""
    return np.gradient(flow[..., 0], axis=-1) + np.gradient(flow[..., 1], axis=-2)


# ---------------------------------------------------------------- energy spectrum


def energy_spectrum(flow2d: np.ndarray, window: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged kinetic-energy spectrum of one (H,W,2) velocity field.

    E(k) is summed over the annulus |k| in [k-0.5, k+0.5), so that sum_k E(k) = mean energy
    (Parseval). k is in cycles per image along the SHORT side; k = 1 is one wavelength
    across the short side. A Hann window suppresses the edge discontinuity that would
    otherwise add a spurious k^-2 tail.
    """
    h, w = flow2d.shape[:2]
    f = flow2d - flow2d.reshape(-1, 2).mean(0)          # remove mean flow (k = 0)
    if window:
        win = np.outer(np.hanning(h), np.hanning(w))
        f = f * win[..., None] / np.sqrt((win ** 2).mean())
    U = np.fft.fft2(f[..., 0]) / (h * w)
    V = np.fft.fft2(f[..., 1]) / (h * w)
    e2d = 0.5 * (np.abs(U) ** 2 + np.abs(V) ** 2)
    ky = np.fft.fftfreq(h) * min(h, w)
    kx = np.fft.fftfreq(w) * min(h, w)
    kk = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    kmax = min(h, w) // 2
    kbin = np.rint(kk).astype(int)
    E = np.bincount(kbin.ravel(), weights=e2d.ravel(), minlength=kmax + 1)[: kmax + 1]
    k = np.arange(kmax + 1)
    return k[1:], E[1:]


def mean_spectrum(flow: np.ndarray, every: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Time-averaged spectrum over flow frames (T,H,W,2)."""
    specs = [energy_spectrum(flow[t]) for t in range(0, len(flow), every)]
    return specs[0][0], np.mean([s[1] for s in specs], axis=0)


def fit_slope(k: np.ndarray, E: np.ndarray, k_lo: float = 4, k_hi: float | None = None) -> tuple[float, float]:
    """Least-squares slope and intercept of log E vs log k on [k_lo, k_hi].

    Default k_hi = kmax / 4: above it, video compression and flow smoothing flatten or kill
    the spectrum (see the caveats cell in notebook 01). Returns (slope, intercept).
    """
    k_hi = k_hi or k.max() / 4
    m = (k >= k_lo) & (k <= k_hi) & (E > 0)
    if m.sum() < 3:
        return np.nan, np.nan
    slope, icpt = np.polyfit(np.log(k[m]), np.log(E[m]), 1)
    return float(slope), float(icpt)


# ---------------------------------------------------------------- warping


def warp_back(next_frame: np.ndarray, flow2d: np.ndarray) -> np.ndarray:
    """Pull frame t+1 back to frame t along the flow: out(x) = I_{t+1}(x + flow(x))."""
    import cv2
    h, w = flow2d.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(next_frame, gx + flow2d[..., 0], gy + flow2d[..., 1],
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def advection_residual(frames: np.ndarray, flow: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Photometric error after flow compensation ("texture swimming" indicator).

    If the image content is really carried by the motion, warping t+1 back along the flow
    reproduces frame t. Generated video often has texture that re-synthesises instead of
    moving, so the residual stays high even where the flow is good.
    Returns mean L1 (0..1 intensity) and mean (1 - SSIM), plus the no-warp baseline L1,
    so that 'residual_ratio' = warped / unwarped is comparable across clips.
    """
    from skimage.metrics import structural_similarity as ssim
    g = frames.astype(np.float32).mean(-1) / 255.0 if frames.ndim == 4 else frames.astype(np.float32) / 255.0
    l1, l1_raw, dssim = [], [], []
    for t in range(len(flow)):
        warped = warp_back(g[t + 1], flow[t])
        m = mask[t] if mask is not None else np.ones_like(g[t], bool)
        if m.sum() < 50:
            continue
        l1.append(np.abs(warped - g[t])[m].mean())
        l1_raw.append(np.abs(g[t + 1] - g[t])[m].mean())
        _, smap = ssim(g[t], warped, data_range=1.0, full=True)
        dssim.append(1 - smap[m].mean())
    if not l1:
        return {"adv_l1": np.nan, "adv_dssim": np.nan, "adv_ratio": np.nan}
    return {"adv_l1": float(np.mean(l1)), "adv_dssim": float(np.mean(dssim)),
            "adv_ratio": float(np.mean(l1) / (np.mean(l1_raw) + 1e-8))}


# ---------------------------------------------------------------- temporal


def temporal_stats(flow: np.ndarray, mask: np.ndarray | None = None, fps: float = 16.0) -> dict:
    """Flow acceleration and the temporal spectrum of per-frame flow magnitude.

    accel_rel: mean |f_{t+1} - f_t| / mean |f_t|  (Eulerian acceleration, dimensionless).
    flicker_peak: max power over the median power of the de-meaned magnitude signal,
                  excluding f = 0. A periodic flicker or chunk boundary gives a sharp peak.
    flicker_freq: frequency (Hz) of that peak.
    hf_frac: fraction of temporal power above fps/4 (frame-to-frame jitter).
    """
    m = mask if mask is not None else np.ones(flow.shape[:3], bool)
    mag = np.linalg.norm(flow, axis=-1)
    per = np.array([mag[t][m[t]].mean() if m[t].any() else np.nan for t in range(len(flow))])
    per = np.nan_to_num(per, nan=np.nanmean(per) if np.isfinite(per).any() else 0.0)
    d = np.diff(flow, axis=0)
    mm = m[1:] & m[:-1]
    acc = np.linalg.norm(d, axis=-1)[mm].mean() if mm.any() else np.nan
    accel_rel = acc / (mag[m].mean() + 1e-8)
    x = per - per.mean()
    P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1 / fps)
    P, fr = P[1:], fr[1:]
    peak = int(np.argmax(P)) if len(P) else 0
    return {"accel_rel": float(accel_rel),
            "flicker_peak": float(P[peak] / (np.median(P) + 1e-12)) if len(P) else np.nan,
            "flicker_freq": float(fr[peak]) if len(P) else np.nan,
            "hf_frac": float(P[fr > fps / 4].sum() / (P.sum() + 1e-12)) if len(P) else np.nan}


# ---------------------------------------------------------------- buoyancy


def buoyancy(flow: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Is the masked region moving up, as hot gas should?

    up_cos: cosine between the mean velocity and 'up' (-v in image coordinates). +1 = straight up.
    up_frac: magnitude-weighted fraction of pixels with an upward component.
    Only meaningful for gas scenes; for liquids gravity points the other way.
    """
    m = mask if mask is not None else np.ones(flow.shape[:3], bool)
    if not m.any():
        return {"up_cos": np.nan, "up_frac": np.nan}
    u, v = flow[..., 0][m], flow[..., 1][m]
    mean = np.array([u.mean(), v.mean()])
    up_cos = -mean[1] / (np.linalg.norm(mean) + 1e-8)
    mag = np.hypot(u, v)
    up_frac = (mag * (v < 0)).sum() / (mag.sum() + 1e-8)
    return {"up_cos": float(up_cos), "up_frac": float(up_frac)}


# ---------------------------------------------------------------- trajectory of the moving region


def trajectory_stats(flow: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Treat the moving region as one body: its mean velocity v_t over time, and a_t = v_{t+1} - v_t.

    vacc_med: median vertical acceleration, px/frame^2, positive = DOWN. A falling object in a
              real clip shows gravity here; "floaty" generated motion shows too little.
    jump_rel: max |a_t| / median |v_t|. A teleport, or a collision without the right impulse,
              gives one huge velocity change.
    acc_cv:   SD of |a_t| / mean |a_t|: how irregular the acceleration is.
    """
    m = mask if mask is not None else np.ones(flow.shape[:3], bool)
    v = np.array([flow[t][m[t]].mean(0) if m[t].any() else [np.nan, np.nan] for t in range(len(flow))])
    ok = np.isfinite(v).all(1)
    v = v[ok]
    if len(v) < 3:
        return {"vacc_med": np.nan, "jump_rel": np.nan, "acc_cv": np.nan}
    a = np.diff(v, axis=0)
    am = np.linalg.norm(a, axis=1)
    return {"vacc_med": float(np.median(a[:, 1])),
            "jump_rel": float(am.max() / (np.median(np.linalg.norm(v, axis=1)) + 1e-6)),
            "acc_cv": float(am.std() / (am.mean() + 1e-9))}


# ---------------------------------------------------------------- intermittency


def tail_stats(x: np.ndarray, prefix: str) -> dict:
    """Excess kurtosis and the 3-sigma tail fraction (Gaussian: 0 and 0.0027)."""
    x = x[np.isfinite(x)]
    if len(x) < 100:
        return {f"{prefix}_kurt": np.nan, f"{prefix}_tail3": np.nan, f"{prefix}_std": np.nan}
    s = x.std() + 1e-12
    return {f"{prefix}_kurt": float(sps.kurtosis(x, fisher=True)),
            f"{prefix}_tail3": float((np.abs(x - x.mean()) > 3 * s).mean()),
            f"{prefix}_std": float(s)}


# ---------------------------------------------------------------- all features


def clip_features(frames: np.ndarray, flow: np.ndarray, mask: np.ndarray | None = None,
                  fps: float = 16.0, k_lo: float = 4) -> dict:
    """Every flow-physics feature of one clip. mask (T-1,H,W) bool restricts to the fluid region."""
    m = mask if mask is not None else np.ones(flow.shape[:3], bool)
    k, E = mean_spectrum(flow, every=max(1, len(flow) // 16))
    slope, _ = fit_slope(k, E, k_lo=k_lo)
    hi = E[k > k.max() / 4].sum() / (E.sum() + 1e-12)
    w, d = vorticity(flow), divergence(flow)
    mag = np.linalg.norm(flow, axis=-1)
    feats = {"spec_slope": slope, "spec_hi_frac": float(hi),
             "flow_mag": float(mag[m].mean()) if m.any() else np.nan,
             "mask_frac": float(m.mean())}
    feats |= tail_stats(w[m], "vort") | tail_stats(d[m], "div")
    feats["div_vort_ratio"] = feats["div_std"] / (feats["vort_std"] + 1e-12)
    feats |= advection_residual(frames, flow, m)
    feats |= temporal_stats(flow, m, fps=fps)
    feats |= buoyancy(flow, m)
    feats |= trajectory_stats(flow, m)
    return feats
