"""A cheap fluid-region mask, computed the SAME way for real and fake clips.

Physics-IQ ships motion masks for its real clips, but there are none for fakes. Using
them for real clips only would make the mask itself a label leak. So every clip gets this
heuristic mask, and the Physics-IQ masks are used only to measure how good it is (IoU).

Mask = moving pixels (|flow| above a clip-relative threshold), optionally intersected with
low-saturation pixels (smoke and steam are grey/white), cleaned with morphology and
smoothed over +-2 frames.
"""
from __future__ import annotations

import numpy as np


def motion_mask(flow: np.ndarray, frames: np.ndarray | None = None, rel: float = 2.0,
                abs_min: float = 0.3, low_sat: float | None = None, min_frac: float = 0.002) -> np.ndarray:
    """(T-1,H,W,2) flow -> (T-1,H,W) bool.

    rel: a pixel moves if |flow| > rel * median |flow| of the clip (camera noise floor).
    abs_min: and |flow| > abs_min px/frame.
    low_sat: if set (e.g. 0.25), also require HSV saturation < low_sat (smoke heuristic).
    If a frame's mask covers < min_frac of the image, the mask falls back to the whole frame
    for that frame, so features never come from 5 pixels.
    """
    import cv2
    mag = np.linalg.norm(flow, axis=-1)
    thr = max(abs_min, rel * float(np.median(mag)))
    m = mag > thr
    if low_sat is not None and frames is not None:
        hsv = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2HSV) for f in frames[:-1]])
        m &= (hsv[..., 1] / 255.0) < low_sat
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = np.stack([cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0 for x in m])
    m = np.stack([cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_OPEN, k) > 0 for x in m])
    # temporal majority over a 5-frame window
    pad = np.pad(m.astype(np.float32), ((2, 2), (0, 0), (0, 0)), mode="edge")
    m = np.stack([pad[t:t + 5].mean(0) >= 0.4 for t in range(len(m))])
    small = m.reshape(len(m), -1).mean(1) < min_frac
    m[small] = True
    return m


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else np.nan
