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

# Non-fluid Physics-IQ scenes: one perspective only (center), both takes, to keep the set small.
NON_FLUID_PERSPECTIVES = ["center"]

# ---------------------------------------------------------------- topics (general scenes)
# Every clip gets ONE topic: the first one in this order whose caption regex matches, or whose
# GenVidBench semantic object label (Vehicles / People / Animals) matches. "other" is the rest.
# Physics errors look different per topic, so every result is also reported per topic.
TOPICS = {
    "crash":         dict(rx=r"\b(crash|crashes|crashed|crashing|collision\w*|collid\w*|accident\w*|wreck\w*|explod\w*|explosion\w*)\b"),
    "gas":           dict(rx=r"\b(smok\w*|steam\w*|fire|fires|flame\w*|fog|foggy|mist|misty|vapou?r)\b"),
    "liquid":        dict(rx=r"\b(water|waters|waterfalls?|watery|waves?|pour\w*|splash\w*|rivers?|rain|raining|rainfall|rainy|liquids?|ocean|sea|lake)\b"),
    "falling_rigid": dict(rx=r"\b(fall\w*|fell|drop\w*|tumbl\w*|bounc\w*|ball|balls|throw\w*|kick\w*|domino\w*|roll\w*)\b"),
    "people":        dict(rx=r"\b(man|men|woman|women|person|people|boy\w*|girl\w*|child\w*|kid\w*|player\w*|athlet\w*|dancer\w*|skater\w*|surfer\w*)\b", label="People"),
    "animals":       dict(rx=r"\b(dog|dogs|cat|cats|horse\w*|bird\w*|fish|cow\w*|lion\w*|elephant\w*)\b", label="Animals"),
    "vehicles":      dict(rx=r"\b(car|cars|truck\w*|bus|train\w*|motorcycl\w*|bike\w*|boat\w*|plane\w*|drift\w*|racing)\b", label="Vehicles"),
    "other":         dict(rx=None),
}
TOPIC_ORDER = list(TOPICS)
# Non-fluid compounds removed before matching ("fire hydrant" is not a fire).
NOT_TOPIC = (r"\bfire\s*(?:hydrant|truck|engine|station|department|extinguisher|fighter|man|men)s?\b"
             r"|\bfire(?:works?|place|fly|flies|fox|arm)\b"
             r"|\bsmash\s+bros\w*|\bcrash\s+(?:bandicoot|course|test\s+dummy)")
# Waves that "crash" or a sea that "collides" with rocks are liquid scenes: rewritten to "waves" first.
WAVE_CRASH = (r"\bwaves?\s+(?:\w+\s+)?(?:crash\w*|collid\w*)|(?:crash\w*|collid\w*)\s+(?:\w+\s+){0,3}waves?\b"
              r"|\b(?:sea|ocean|surf|water)\s+(?:\w+\s+){0,4}collid\w*")
OBJECT_LABELS = {0: "Others", 1: "Animals", 2: "Buildings", 3: "Cartoon", 4: "Food", 5: "Game", 6: "Natures",
                 7: "Vehicles", 8: "People", 9: "Plants"}

# Clips kept per (generator, topic) for fakes and per topic for real web clips (Vript).
QUOTA_FAKE = 8           # 3 generators x 8 topics x 8 = up to 192 fakes
QUOTA_REAL_WEB = 20      # 8 topics x 20 = up to 160 real web clips (crash will have fewer: rare in real video)
VRIPT_GB = 10.0          # prefix of the 49 GB Vript archive that is streamed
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
