"""Dense optical flow: RAFT (torchvision raft_large) and Farnebäck (OpenCV) as a cheap baseline.

Convention used everywhere in this package:
    flow[t] has shape (H, W, 2), flow[..., 0] = u (pixels/frame to the right),
    flow[..., 1] = v (pixels/frame DOWN, image convention).
    flow[t] maps frame t -> frame t+1:  I_{t+1}(x + flow[t](x)) ~= I_t(x).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from . import config as C

FLOW_SHORT_SIDE = 256    # common analysis scale: the lowest native short side among the fakes (ModelScope 256 px)


def resize_short(frames: np.ndarray, short: int = FLOW_SHORT_SIDE, multiple: int = 8) -> np.ndarray:
    """Resize (T,H,W[,3]) so the short side is `short` and both sides are divisible by `multiple`."""
    import cv2
    h, w = frames.shape[1:3]
    s = short / min(h, w)
    nh, nw = int(round(h * s / multiple) * multiple), int(round(w * s / multiple) * multiple)
    return np.stack([cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA) for f in frames])


def farneback(frames: np.ndarray) -> np.ndarray:
    """Farnebäck flow for consecutive pairs. frames: (T,H,W,3) uint8 RGB -> (T-1,H,W,2) float32."""
    import cv2
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) if f.ndim == 3 else f for f in frames]
    out = [cv2.calcOpticalFlowFarneback(g[t], g[t + 1], None, pyr_scale=0.5, levels=4, winsize=15,
                                        iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
           for t in range(len(g) - 1)]
    return np.stack(out).astype(np.float32)


_RAFT = {}


def _raft(device):
    import torch
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    key = str(device)
    if key not in _RAFT:
        weights = Raft_Large_Weights.DEFAULT
        model = raft_large(weights=weights, progress=False).eval().to(device)
        _RAFT[key] = (model, weights.transforms())
    return _RAFT[key]


def raft(frames: np.ndarray, device=None, batch: int = 4, num_flow_updates: int = 12) -> np.ndarray:
    """RAFT-large flow for consecutive pairs. Runs fp32 (RAFT's correlation volume is unstable in fp16).

    frames: (T,H,W,3) uint8 RGB with H, W divisible by 8 -> (T-1,H,W,2) float32.
    """
    import torch
    device = device or C.get_device()
    model, tf = _raft(device)
    x = torch.from_numpy(frames).permute(0, 3, 1, 2)  # T,3,H,W uint8
    out = []
    with torch.inference_mode():
        for i in range(0, len(x) - 1, batch):
            a, b = x[i:i + batch], x[i + 1:i + 1 + batch]
            a = a[:len(b)]
            a, b = tf(a, b)
            flows = model(a.to(device), b.to(device), num_flow_updates=num_flow_updates)
            out.append(flows[-1].permute(0, 2, 3, 1).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def flow_for_clip(path: str | Path, method: str = "raft", max_frames: int | None = None,
                  short: int = FLOW_SHORT_SIDE, cache: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Frames (resized) and flow for one clip, cached as .npz under data/cache/flow/<method>/.

    Flow is stored as float16 to keep the cache small (~1 GB for 150 clips at 384 px);
    the 1e-3 px rounding is far below RAFT's own end-point error (~1 px on Sintel).
    """
    from .data import load_video
    path = Path(path)
    f_cache = C.CACHE / "flow" / method / f"{path.stem}_{short}_{max_frames}.npz"
    frames = resize_short(load_video(path, max_frames=max_frames), short)
    if cache and f_cache.exists():
        return frames, np.load(f_cache)["flow"].astype(np.float32)
    flow = raft(frames) if method == "raft" else farneback(frames)
    if cache:
        f_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f_cache, flow=flow.astype(np.float16))
    return frames, flow


def flows_for_manifest(df, method: str = "raft", max_frames: int | None = None) -> None:
    """Precompute and cache flow for every clip in a manifest (progress bar)."""
    for p in tqdm(df.path, desc=f"flow:{method}"):
        flow_for_clip(C.ROOT / p, method=method, max_frames=max_frames)
