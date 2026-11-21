"""A cheap fluid-region mask, computed the SAME way for real and fake clips.

Physics-IQ ships motion masks for its real clips, but there are none for fakes. Using
them for real clips only would make the mask itself a label leak. So every clip gets this
heuristic mask, and the Physics-IQ masks are used only to measure how good it is (IoU).

Mask = moving pixels (|flow| above a clip-relative threshold; a frame with none gets its top 5 %
most-moving pixels instead), optionally intersected with low-saturation pixels (smoke and steam are
grey/white), cleaned with morphology.

Changed 2026-11-21 (review): the top-5 % rule used to apply to EVERY frame, and a +-2-frame majority
vote smeared moving objects along their path. On the toy ball (RAFT flow) 84 % of the mask was
background and gravity came out 0.046 px/frame^2 instead of 0.35; now 13 % and 0.218 (scratch/mask_ab.py).
"""
from __future__ import annotations

import numpy as np


def motion_mask(flow: np.ndarray, frames: np.ndarray | None = None, rel: float = 2.0,
                abs_min: float = 0.3, low_sat: float | None = None, top_frac: float = 0.05) -> np.ndarray:
    """(T-1,H,W,2) flow -> (T-1,H,W) bool.

    A pixel is in the mask if |flow| > rel * median|flow| of the clip AND > abs_min px/frame.
    A frame where no pixel passes gets its top `top_frac` most-moving pixels instead, so a nearly
    static clip (most real Physics-IQ clips at 8 fps / 256 px move < 0.1 px/frame) still gets a
    small mask by the same rule a moving fake gets, never the whole frame.
    low_sat: if set (e.g. 0.25), also require HSV saturation < low_sat (smoke heuristic).
    """
    import cv2
    mag = np.linalg.norm(flow, axis=-1)
    thr = max(abs_min, rel * float(np.median(mag)))
    q = np.quantile(mag.reshape(len(mag), -1), 1 - top_frac, axis=1)[:, None, None]
    above = mag > thr
    empty = ~above.reshape(len(above), -1).any(1)
    m = above | ((mag >= q) & empty[:, None, None])
    if low_sat is not None and frames is not None:
        hsv = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2HSV) for f in frames[:-1]])
        m &= (hsv[..., 1] / 255.0) < low_sat
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = np.stack([cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0 for x in m])
    return np.stack([cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_OPEN, k) > 0 for x in m])


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else np.nan
