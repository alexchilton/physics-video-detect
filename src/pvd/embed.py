"""Frozen-encoder clip embeddings used by notebooks 04 and 05 (same code, same cache).

* DINOv2-S CLS token of each of the 14 common-view frames: (14, 384).
* V-JEPA 2 encoder tokens of the first 12 common-view frames, mean-pooled: (1408,).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from . import config as C, features as FT, jepa_surprise as J

DINO = "facebook/dinov2-small"


@lru_cache(1)
def _dino():
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(DINO)
    model = AutoModel.from_pretrained(DINO, attn_implementation="eager").eval().to(C.get_device())
    return proc, model


@lru_cache(1)
def _vjepa():
    return J.load_model("vitg", C.get_device())


def cached(name: str, row, fn):
    f = C.CACHE / "emb" / name / f"{row.clip_id}.npy"
    if f.exists():
        return np.load(f)
    v = fn(row)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, v)
    return v


def dino_tokens(frames: np.ndarray) -> np.ndarray:
    proc, model = _dino()
    x = proc(images=list(frames), return_tensors="pt")["pixel_values"].to(C.get_device())
    with torch.inference_mode():
        return model(pixel_values=x).last_hidden_state.float().cpu().numpy()   # T, 1+P, D


def _dino_cls(row):
    fr, _ = FT.view_frames(row, FT.COMMON)
    return dino_tokens(fr)[:, 0]


def _vjepa_pool(row):
    vj = _vjepa()
    fr = J._view_frames(row, FT.COMMON)[:12]
    x = J.preprocess(fr, vj.config.crop_size).to(C.get_device(), next(vj.parameters()).dtype).unsqueeze(0)
    with torch.inference_mode():
        return vj.encoder(pixel_values_videos=x).last_hidden_state.float().mean(1)[0].cpu().numpy()


def dino_cls(row) -> np.ndarray:
    return cached("dino_cls", row, _dino_cls)


def vjepa_pool(row) -> np.ndarray:
    return cached("vjepa_pool", row, _vjepa_pool)


def restrav(z: np.ndarray) -> dict:
    """Step lengths and turning angles of a (T, D) embedding trajectory (ReStraV)."""
    d = np.diff(z, axis=0)
    step = np.linalg.norm(d, axis=1)
    cos = (d[1:] * d[:-1]).sum(1) / (step[1:] * step[:-1] + 1e-9)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return {"step_mean": step.mean(), "step_sd": step.std(), "step_max": step.max(),
            "turn_mean": ang.mean(), "turn_sd": ang.std(), "turn_max": ang.max()}
