"""AI-generated image detection helpers for the images/ tutorials (GenImage).

Tiny GenImage (Kaggle yangsangtai/tiny-genimage, CC BY-NC-SA 4.0): 7 generators, each with its own
2,500 ImageNet real images ("nature") and 2,500 generated images ("ai"), split 2,000 train / 500 val.
Every generated image is a PNG; every real image is an ImageNet JPEG (quality 96).

Unbiased Tiny GenImage (Kaggle cartografia/unbiased-tiny-genimage, CC BY-NC-SA 4.0): every image a
JPEG, real images in one Nature folder, generated images per generator. Built to remove the JPEG leak.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

ROOT = C.DATA / "genimage"
GEN_NAMES = {"imagenet_ai_0419_biggan": "BigGAN", "imagenet_ai_0419_vqdm": "VQDM", "imagenet_ai_0424_sdv5": "SD 1.5",
             "imagenet_ai_0424_wukong": "Wukong", "imagenet_ai_0508_adm": "ADM", "imagenet_glide": "GLIDE",
             "imagenet_midjourney": "Midjourney"}
UNBIASED_NAMES = {"BigGAN": "BigGAN", "VQDM": "VQDM", "stable_diffusion_v_1_5": "SD 1.5", "wukong": "Wukong",
                  "ADM": "ADM", "glide": "GLIDE", "Midjourney": "Midjourney"}


def tiny_rows() -> pd.DataFrame:
    """Tiny GenImage: one row per file with generator, split (train/val), label (1 = generated), group.

    group = the generator folder: each folder has its own real images, so a generator and 'its'
    real images move together in leave-one-generator-out.
    """
    rows = []
    for folder, gen in GEN_NAMES.items():
        for split in ["train", "val"]:
            for cls, lab in [("ai", 1), ("nature", 0)]:
                for p in sorted((ROOT / "tiny" / folder / split / cls).glob("*")):
                    rows.append({"path": str(p), "set": "tiny", "generator": gen, "split": split, "label": lab, "group": gen})
    return pd.DataFrame(rows)


def unbiased_rows() -> pd.DataFrame:
    rows = []
    for folder, gen in UNBIASED_NAMES.items():
        for p in sorted((ROOT / "unbiased" / folder).glob("*")):
            rows.append({"path": str(p), "set": "unbiased", "generator": gen, "label": 1})
    for p in sorted((ROOT / "unbiased" / "Nature").glob("*")):
        rows.append({"path": str(p), "set": "unbiased", "generator": "real", "label": 0})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- file facts (no pixels)
def file_facts(path: str | Path) -> dict:
    """What the FILE says, before anyone looks at the picture: format, size, bytes per pixel, JPEG
    quantisation (the DC step of the luma table; 0 for non-JPEG)."""
    from PIL import Image
    p = Path(path)
    with Image.open(p) as im:
        w, h = im.size
        fmt = im.format
        q = im.quantization[0][0] if fmt == "JPEG" and getattr(im, "quantization", None) else 0
    return {"is_png": int(fmt == "PNG"), "is_jpeg": int(fmt == "JPEG"), "width": w, "height": h, "aspect": w / h,
            "square": int(w == h), "bytes_per_px": p.stat().st_size / (w * h), "jpeg_q_dc": q}


FACTS = ["is_png", "is_jpeg", "width", "height", "aspect", "square", "bytes_per_px", "jpeg_q_dc"]


# ----------------------------------------------------------------- JPEG blockiness (pixels, but only compression)
def blockiness(gray: np.ndarray) -> float:
    """JPEG compresses 8x8 blocks independently, so the jump between neighbouring pixels is larger at
    block borders (every 8th column/row) than inside a block. Ratio of the mean absolute jump at
    8-px borders to the mean jump elsewhere: about 1 for an image never JPEG-compressed, above 1 after."""
    g = gray.astype(np.float32)
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    bx = dx[:, 7::8].mean() / (np.delete(dx, np.s_[7::8], axis=1).mean() + 1e-6)
    by = dy[7::8, :].mean() / (np.delete(dy, np.s_[7::8], axis=0).mean() + 1e-6)
    return float((bx + by) / 2)


def load_rgb(path: str | Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


# ----------------------------------------------------------------- equalise format AND size
def equalise(img: np.ndarray, size: int = 224, quality: int = 96) -> np.ndarray:
    """Centre-crop to a square, resize to `size`, and round-trip through JPEG at `quality`.

    Applied to real and generated images alike, it removes three leaks at once: file format (PNG vs
    JPEG), image size and aspect ratio. It also removes some genuine generator traces; the tutorial
    shows both effects.
    """
    import io
    from PIL import Image
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    im = Image.fromarray(img[y0:y0 + s, x0:x0 + s]).resize((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


# ----------------------------------------------------------------- CLIP features (UnivFD-style)
CLIP_ID = "openai/clip-vit-large-patch14"


_CLIP = None


def _clip():
    global _CLIP
    if _CLIP is None:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        dev = C.get_device()
        model = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16 if dev != "cpu" else torch.float32).eval().to(dev)
        _CLIP = (model, CLIPProcessor.from_pretrained(CLIP_ID), dev)
    return _CLIP


def clip_features(images: list[np.ndarray], batch: int = 32) -> np.ndarray:
    """L2-normalised CLIP ViT-L/14 image embeddings (768-d). UnivFD (Ojha et al. 2023) showed a linear
    probe on these frozen features generalises across generators better than a CNN trained end to end."""
    import torch
    model, proc, dev = _clip()
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), batch):
            x = proc(images=images[i:i + batch], return_tensors="pt")["pixel_values"].to(dev, model.dtype)
            f = model.get_image_features(pixel_values=x)
            # transformers 5.x returns an output object; pooler_output is the projected 768-d embedding
            # (checked 2026-11-21: equals visual_projection(vision_model(x).pooler_output)).
            f = (f.pooler_output if hasattr(f, "pooler_output") else f).float()
            out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    return np.concatenate(out)


def cached_clip(name: str, paths: list[str], transform=None, chunk: int = 256) -> np.ndarray:
    """CLIP features of `paths` (optionally after `transform`), cached as data/genimage/features/<name>.npy.
    Images are decoded in chunks so memory stays small."""
    f = ROOT / "features" / f"{name}.npy"
    if f.exists():
        return np.load(f)
    parts = []
    for i in range(0, len(paths), chunk):
        imgs = [load_rgb(p) for p in paths[i:i + chunk]]
        if transform is not None:
            imgs = [transform(x) for x in imgs]
        parts.append(clip_features(imgs))
    feats = np.concatenate(parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, feats)
    return feats
