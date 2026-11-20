"""V-JEPA 2 "surprise": how badly does the model predict the latent future of a clip?

Adapted from Garrido et al. 2025 (github.com/facebookresearch/jepa-intuitive-physics):

    for each window start s (stride `stride` frames):
        context = frames[s : s+M]               M = context frames
        future  = frames[s+M : s+M+N]           N = horizon frames
        z_ctx   = encoder(context)              <- sees the past ONLY
        z_all   = encoder(context + future)     <- target encoder (same weights in V-JEPA 2 release)
        z_hat   = predictor(z_ctx, positions of future tokens)
        surprise(s) = mean | z_hat - LN(z_all[future tokens]) |       (L1, per token)

Why two encoder passes: VJEPA2Model.forward() in transformers encodes the full clip and then
gathers context tokens from it. Those tokens have attended to the future, which leaks the
answer into the context. We call the encoder on the context alone instead.

Token order: the 3D patch embedding flattens (t, h, w) time-major, so the first
M/tubelet * (H/p)*(W/p) tokens are exactly the context frames.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from . import config as C

MODEL_IDS = {
    "vitl": "facebook/vjepa2-vitl-fpc64-256",
    "vith": "facebook/vjepa2-vith-fpc64-256",
    "vitg": "facebook/vjepa2-vitg-fpc64-256",
    "vitg384": "facebook/vjepa2-vitg-fpc64-384",
}


@dataclass(frozen=True)
class SurpriseCfg:
    model: str = "vitl"
    context: int = 8         # frames of past the predictor sees (even: tubelet = 2). Yuan et al.: 8
    horizon: int = 8         # frames to predict. Yuan et al.: window 16 = context 8 + horizon 8
    stride: int = 8          # frames between window starts. Yuan: 8; Garrido: 2
    frame_step: int = 1      # temporal subsampling of the 16 fps clip (2 -> 8 fps)

    def tag(self) -> str:
        return f"{self.model}_c{self.context}_h{self.horizon}_s{self.stride}_f{self.frame_step}"


_MODELS = {}


def load_model(name: str = "vitl", device=None):
    import torch
    from transformers import AutoModel
    device = device or C.get_device()
    key = (name, str(device))
    if key not in _MODELS:
        dtype = C.half_dtype(device)
        model = AutoModel.from_pretrained(MODEL_IDS[name], dtype=dtype, attn_implementation="sdpa")
        model = model.eval().to(device)
        _MODELS[key] = model
    return _MODELS[key]


def preprocess(frames: np.ndarray, crop: int = 256) -> "torch.Tensor":
    """(T,H,W,3) uint8 -> (T,3,crop,crop) float normalised. Resize short side to crop*292/256,
    centre-crop, ImageNet mean/std (the VJEPA2VideoProcessor recipe)."""
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    h, w = x.shape[-2:]
    short = int(round(crop * 292 / 256))
    s = short / min(h, w)
    x = F.interpolate(x, size=(int(round(h * s)), int(round(w * s))), mode="bilinear", antialias=True,
                      align_corners=False)
    h, w = x.shape[-2:]
    top, left = (h - crop) // 2, (w - crop) // 2
    x = x[..., top:top + crop, left:left + crop]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


def crop_box(h: int, w: int, crop: int = 256) -> tuple[int, int, int, int]:
    """(top, left, height, width) of the model's centre crop in original pixel coordinates."""
    side = min(h, w)
    return (h - side) // 2, (w - side) // 2, side, side


def _window_surprise(model, video, cfg: SurpriseCfg):
    """video: (T,3,S,S) tensor on device. Returns (scores[n_win], maps[n_win, Tt, Hp, Wp], starts)."""
    import torch
    import torch.nn.functional as F
    p = model.config.patch_size
    tub = model.config.tubelet_size
    S = video.shape[-1]
    hp = wp = S // p
    per_t = hp * wp
    M, N = cfg.context, cfg.horizon
    starts = list(range(0, video.shape[0] - (M + N) + 1, cfg.stride))
    scores, maps = [], []
    dev = video.device
    n_ctx, n_tgt = (M // tub) * per_t, (N // tub) * per_t
    ctx_ids = [torch.arange(n_ctx, device=dev).unsqueeze(0)]
    tgt_ids = [torch.arange(n_ctx, n_ctx + n_tgt, device=dev).unsqueeze(0)]
    with torch.inference_mode():
        for s in starts:
            clip = video[s:s + M + N].unsqueeze(0)                     # 1,T,3,S,S
            z_ctx = model.encoder(pixel_values_videos=clip[:, :M]).last_hidden_state
            z_all = model.encoder(pixel_values_videos=clip).last_hidden_state
            z_tgt = F.layer_norm(z_all[:, n_ctx:n_ctx + n_tgt].float(), (z_all.shape[-1],))
            z_hat = model.predictor(encoder_hidden_states=z_ctx, context_mask=ctx_ids,
                                    target_mask=tgt_ids).last_hidden_state.float()
            err = (z_hat - z_tgt).abs().mean(-1)[0]                    # per token L1 (Garrido)
            l2 = (z_hat - z_tgt).pow(2).mean(-1)[0]
            cos = 1 - F.cosine_similarity(z_hat, z_tgt, dim=-1)[0]      # Yuan et al. use cosine
            scores.append([err.mean().item(), l2.mean().item(), cos.mean().item()])
            maps.append(err.view(N // tub, hp, wp).cpu().numpy())
    scores = np.array(scores).reshape(-1, 3)
    return scores, np.stack(maps) if maps else np.zeros((0,)), np.array(starts)


# ----------------------------------------------------------------- controls
def make_control(frames: np.ndarray, kind: str, seed: int = C.SEED) -> np.ndarray:
    """original | reversed | vflip | shuffled. Each is a physics violation of known kind:
    reversed = time arrow (smoke un-mixes), vflip = gravity points up, shuffled = no continuity."""
    if kind == "original":
        return frames
    if kind == "reversed":
        return frames[::-1].copy()
    if kind == "vflip":
        return frames[:, ::-1].copy()
    if kind == "shuffled":
        idx = np.random.default_rng(seed).permutation(len(frames))
        return frames[idx]
    raise ValueError(kind)


CONTROLS = ["original", "reversed", "vflip", "shuffled"]


def surprise_for_frames(frames: np.ndarray, cfg: SurpriseCfg = SurpriseCfg(), device=None) -> dict:
    """Surprise curve + spatial maps for one (T,H,W,3) uint8 clip."""
    device = device or C.get_device()
    model = load_model(cfg.model, device)
    crop = model.config.crop_size
    fr = frames[::cfg.frame_step]
    video = preprocess(fr, crop).to(device=device, dtype=next(model.parameters()).dtype)
    scores, maps, starts = _window_surprise(model, video, cfg)
    t_pred = (starts + cfg.context) * cfg.frame_step        # first predicted frame, in input-frame units
    l1 = scores[:, 0]
    return {"curve": l1, "curve_l2": scores[:, 1], "curve_cos": scores[:, 2], "maps": maps, "t": t_pred,
            "max": float(l1.max()) if len(l1) else np.nan, "mean": float(l1.mean()) if len(l1) else np.nan}


def surprise_for_clip(path: str | Path, cfg: SurpriseCfg = SurpriseCfg(), controls=CONTROLS,
                      cache: bool = True, max_frames: int | None = None) -> dict:
    """Surprise for an arbitrary file (single-clip mode); use surprise_for_row for manifest rows."""
    """Surprise for a clip and its controls; cached as .npz per (clip, cfg, control)."""
    from .data import load_video
    path = Path(path)
    frames = None
    out = {}
    for kind in controls:
        f = C.CACHE / "surprise" / cfg.tag() / f"{path.stem}_{kind}_{max_frames}.npz"
        if cache and f.exists():
            d = np.load(f)
            out[kind] = {k: d[k] for k in d.files} | {"max": float(d["max"]), "mean": float(d["mean"])}
            continue
        if frames is None:
            frames = load_video(path, max_frames=max_frames)
        r = surprise_for_frames(make_control(frames, kind), cfg)
        if cache:
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, curve=r["curve"], curve_l2=r["curve_l2"], curve_cos=r["curve_cos"],
                                maps=r["maps"].astype(np.float16), t=r["t"], max=r["max"], mean=r["mean"])
        out[kind] = r
    return out


def control_features(res: dict) -> dict:
    """Per-clip scalar features, including where the original sits among its controls.

    ratio_<c> = max surprise(original) / max surprise(control). A physical clip should be
    LESS surprising than its broken versions (ratio < 1). A generated clip whose own physics
    is already broken is expected to sit closer to its controls (ratio nearer 1).
    """
    o = res["original"]
    f = {"jepa_max": o["max"], "jepa_mean": o["mean"],
         "jepa_std": float(np.std(o["curve"])) if len(o["curve"]) else np.nan}
    for d in ("l2", "cos"):          # distance ablation (Garrido: L1; Yuan: cosine)
        c = o.get(f"curve_{d}")
        if c is not None and len(c):
            f[f"jepa_{d}_max"], f[f"jepa_{d}_mean"] = float(np.max(c)), float(np.mean(c))
    for c in res:
        if c != "original":
            f[f"jepa_ratio_{c}"] = o["max"] / (res[c]["max"] + 1e-8)
            f[f"jepa_mratio_{c}"] = o["mean"] / (res[c]["mean"] + 1e-8)
    return f


def _view_frames(row, view):
    """Clip frames in a features.View (fps + length), at stored resolution (preprocess resizes)."""
    from .data import common_view, load_video
    fr = common_view(load_video(C.ROOT / row.path), row.fps, view.fps)
    return fr[: view.frames] if view.frames else fr


def surprise_for_row(row, cfg: SurpriseCfg, view, controls=CONTROLS, cache: bool = True) -> dict:
    """Surprise of one manifest row (and its controls) in a view. Cached per clip/view/cfg/control."""
    out, frames = {}, None
    for kind in controls:
        f = C.CACHE / "surprise" / view.name / cfg.tag() / f"{row.clip_id}_{kind}.npz"
        if cache and f.exists():
            d = np.load(f)
            out[kind] = {k: d[k] for k in d.files} | {"max": float(d["max"]), "mean": float(d["mean"])}
            continue
        if frames is None:
            frames = _view_frames(row, view)
        r = surprise_for_frames(make_control(frames, kind), cfg)
        if cache:
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, curve=r["curve"], curve_l2=r["curve_l2"], curve_cos=r["curve_cos"],
                                maps=r["maps"].astype(np.float16), t=r["t"], max=r["max"], mean=r["mean"])
        out[kind] = r
    return out


def surprise_for_manifest(df, cfg: SurpriseCfg, view, controls=CONTROLS):
    """One row of scalar surprise features per clip (see control_features)."""
    import pandas as pd
    rows = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc=f"jepa:{view.name}:{cfg.tag()}"):
        res = surprise_for_row(r, cfg, view, controls)
        rows.append({"clip_id": r.clip_id} | control_features(res) | {"cfg": cfg.tag()})
    return pd.DataFrame(rows)


def cfg_dict(cfg: SurpriseCfg) -> dict:
    return asdict(cfg)
