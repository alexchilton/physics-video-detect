"""Shared configuration: paths, normalisation constants, seeds, device.

Every notebook imports from here so that one number means one thing everywhere.
Tuning numbers live in this one block; notebooks override them in their own config cell.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"                       # untouched downloads
CLIPS = DATA / "clips"                   # normalised clips (same fps / size / codec)
GENERATED_MATCHED = DATA / "generated_matched"   # your own I2V fakes go here
CACHE = DATA / "cache"                   # flow fields, embeddings, surprise curves
MANIFEST = DATA / "manifest.csv"
OUTPUTS = ROOT / "outputs"               # figures, videos, tables written by notebooks

# ---------------------------------------------------------------- normalisation
FPS = 16                 # Physics-IQ ships a native 16 FPS split, so real clips are never resampled in time
CLIP_SECONDS = 5.0       # Physics-IQ "testing" segments are 5 s long
SHORT_SIDE = 512         # short side after resize; aspect ratio kept, long side rounded to even
CODEC = "libx264"
CRF = 23                 # same CRF for real and fake so the last compression step is identical
PRESET = "medium"

# ---------------------------------------------------------------- data selection
# Physics-IQ scenario names (the suffix after "trimmed-") that involve fluids or combustion.
SMOKE_SCENARIOS = ["paper-smoke", "lit-candle", "match", "match-blows-balloon"]
LIQUID_SCENARIOS = [
    "fill-glass-red-drink", "juice-in-water", "water-in-juice", "liquid-on-duck",
    "liquid-overfill", "siphon", "paint-on-glass", "napkin-soak", "domino-in-juice",
    "potato-in-water", "paper-in-water", "paper-fall-water",
]
FLUID_SCENARIOS = SMOKE_SCENARIOS + LIQUID_SCENARIOS

# Non-fluid Physics-IQ scenes form a CONTROL stratum: does a signal track fluids, or just real-vs-generated?
# One perspective only (center), both takes, to keep it small.
NON_FLUID_PERSPECTIVES = ["center"]

# Caption keywords for internet fakes, one list per category.
GAS_KEYWORDS = ["smoke", "steam", "fire", "fog", "vapor", "vapour", "mist", "flame"]
LIQUID_KEYWORDS = ["pouring", "pour", "splash", "water", "wave", "waterfall", "river", "rain", "liquid"]
NON_FLUID_KEYWORDS = ["ball", "bounce", "bouncing", "falling", "rolling", "domino", "collide", "collision",
                      "pendulum", "juggling", "billiard"]
KEYWORDS = GAS_KEYWORDS + LIQUID_KEYWORDS + NON_FLUID_KEYWORDS
# Clips kept per generator and category (3 generators x 55 = 165 fakes).
QUOTA = {"gas": 20, "liquid": 20, "non_fluid": 15}
MAX_GENERATED = 200      # total cap on internet fakes

SEED = 0


def seed_everything(seed: int = SEED) -> None:
    """Fix python, numpy and torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_device():
    """CUDA if present, else Apple MPS, else CPU."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def half_dtype(device):
    """bf16 on CUDA (if supported), fp16 on MPS, fp32 on CPU."""
    import torch
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


for _p in (RAW, CLIPS, GENERATED_MATCHED, CACHE, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)
