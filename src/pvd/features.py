"""Per-clip feature tables: flow physics + nuisance baselines, in a fixed "view".

A VIEW fixes how every clip is seen before any feature is computed:
    fps      - integer-subsampled to about this frame rate
    frames   - cut to this many frames (None = all)
    short    - analysis short side in pixels
The "common" view is the lowest common denominator of the internet fakes
(8 fps, 14 frames = SVD's length, 256 px = ModelScope's size), so real and fake clips are
compared like with like. The "native" view (16 fps, full 5 s) is for Physics-IQ against
your own matched image-to-video fakes.

NUISANCE features are things that are NOT physics but differ between sources (sharpness,
resolution, brightness). They go into the same table so that every physics AUC can be read
next to "how well would a dumb sharpness detector do on this exact data".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import config as C
from . import flow as FL
from . import masks as MK
from . import physics as P
from .data import common_view, load_video


@dataclass(frozen=True)
class View:
    name: str
    fps: float
    frames: int | None
    short: int = FL.FLOW_SHORT_SIDE


COMMON = View("common", fps=8, frames=14)
NATIVE = View("native", fps=16, frames=None)

PHYSICS_FEATURES = ["spec_slope", "spec_hi_frac", "vort_kurt", "vort_tail3", "div_kurt", "div_tail3",
                    "div_vort_ratio", "adv_l1", "adv_dssim", "adv_ratio", "accel_rel", "flicker_peak",
                    "hf_frac", "up_cos", "up_frac", "vacc_med", "jump_rel", "acc_cv", "flow_mag_s"]
IMAGE_NUISANCE = ["sharpness", "native_short", "brightness", "contrast", "img_hi_frac"]
# File-format facts a detector can read without looking at motion (review 2026-11-21: native fps alone
# gave AUC 0.000, duration 0.020). eff_fps is the frame rate the COMMON view actually runs at.
FORMAT_NUISANCE = ["eff_fps", "native_fps", "native_duration", "aspect"]
NUISANCE_FEATURES = IMAGE_NUISANCE + FORMAT_NUISANCE


def format_features(df: pd.DataFrame, view: "View | None" = None) -> pd.DataFrame:
    """Per-clip format columns computed from the manifest alone."""
    view = view or COMMON
    out = df.copy()
    step = np.maximum(1, np.round(out.fps / view.fps)).astype(int)
    out["eff_fps"] = out.fps / step
    out["aspect"] = out.native_w / out.native_h
    return out


def nuisance(frames: np.ndarray, native_short: int) -> dict:
    """Image statistics that a detector could exploit without any physics."""
    import cv2
    g = frames.astype(np.float32).mean(-1)
    lap = np.mean([cv2.Laplacian(x, cv2.CV_32F).var() for x in g])
    F2 = np.abs(np.fft.fft2(g[0] - g[0].mean())) ** 2
    ky = np.abs(np.fft.fftfreq(g.shape[1]))[:, None]
    kx = np.abs(np.fft.fftfreq(g.shape[2]))[None, :]
    hi = F2[np.maximum(ky, kx) > 0.25].sum() / (F2.sum() + 1e-12)
    return {"sharpness": float(np.log10(lap + 1e-6)), "native_short": native_short,
            "brightness": float(g.mean()), "contrast": float(g.std()), "img_hi_frac": float(hi)}


def view_frames(row, view: View) -> tuple[np.ndarray, float]:
    """Decode a manifest row's clip in `view`. Returns frames and the effective fps."""
    fr = load_video(C.ROOT / row.path)
    step = max(1, int(round(row.fps / view.fps)))
    fr = common_view(fr, row.fps, view.fps)
    if view.frames:
        fr = fr[: view.frames]
    return FL.resize_short(fr, view.short), row.fps / step


def clip_flow(row, view: View, method: str = "raft") -> tuple[np.ndarray, np.ndarray, float]:
    """Frames, flow (cached per clip/view/method) and effective fps."""
    frames, fps = view_frames(row, view)
    f = C.CACHE / "flow" / method / view.name / f"{row.clip_id}.npz"
    if f.exists():
        flow = np.load(f)["flow"].astype(np.float32)
    else:
        flow = FL.raft(frames) if method == "raft" else FL.farneback(frames)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, flow=flow.astype(np.float16))
    return frames, flow, fps


def features_for_row(row, view: View, method: str = "raft", use_mask: bool = True) -> dict:
    frames, flow, fps = clip_flow(row, view, method)
    mask = MK.motion_mask(flow, frames) if use_mask else None
    f = P.clip_features(frames, flow, mask, fps=fps)
    f["flow_mag_s"] = f["flow_mag"] * fps          # px per second: comparable across fps
    f |= nuisance(frames, int(min(row.native_w, row.native_h)))
    f["eff_fps"], f["n_used"] = fps, len(frames)
    return f


def feature_table(df: pd.DataFrame, view: View = COMMON, method: str = "raft", use_mask: bool = True,
                  cache: bool = True) -> pd.DataFrame:
    """Features for every manifest row; cached as CSV keyed by view/method/mask."""
    out = C.CACHE / "features" / f"flow_{view.name}_{method}_{'mask' if use_mask else 'full'}.csv"
    done = pd.read_csv(out) if cache and out.exists() else pd.DataFrame(columns=["clip_id"])
    todo = df[~df.clip_id.isin(done.clip_id)]
    rows = []
    for _, r in tqdm(todo.iterrows(), total=len(todo), desc=f"features:{view.name}:{method}"):
        rows.append({"clip_id": r.clip_id} | features_for_row(r, view, method, use_mask))
    if rows:
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        done.to_csv(out, index=False)
    return format_features(df.merge(done, on="clip_id", how="left"), view)
