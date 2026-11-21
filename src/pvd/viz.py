"""Plots, diagrams and videos used across the notebooks."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REAL_C, FAKE_C, CTRL_C = "#2b6cb0", "#c05621", "#718096"


# ---------------------------------------------------------------- diagrams
def pipeline_diagram(steps: list[str | tuple[str, str]], title: str = "", ax=None, colors=None, width=2.6):
    """Left-to-right box-and-arrow diagram. steps: 'label' or ('label', 'small note')."""
    n = len(steps)
    if ax is None:
        _, ax = plt.subplots(figsize=(max(8, 2.9 * n), 2.2))
    colors = colors or ["#ebf4ff"] * n
    for i, s in enumerate(steps):
        lab, note = (s, "") if isinstance(s, str) else s
        x = i * (width + 0.6)
        ax.add_patch(FancyBboxPatch((x, 0), width, 1, boxstyle="round,pad=0.05,rounding_size=0.12",
                                    fc=colors[i], ec="#2d3748", lw=1.2))
        ax.text(x + width / 2, 0.62 if note else 0.5, lab, ha="center", va="center", fontsize=10.5, weight="bold")
        if note:
            ax.text(x + width / 2, 0.27, note, ha="center", va="center", fontsize=8.5, color="#4a5568")
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + width + 0.05, 0.5), (x + width + 0.55, 0.5),
                                         arrowstyle="-|>", mutation_scale=14, color="#2d3748"))
    ax.set_xlim(-0.2, n * (width + 0.6) - 0.4)
    ax.set_ylim(-0.25, 1.25)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=12, loc="left")
    return ax


def jepa_window_diagram(n_frames: int = 40, context: int = 16, horizon: int = 8, stride: int = 4,
                        n_show: int = 4, ax=None):
    """Sliding context/target windows over a clip's timeline."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 0.6 + 0.45 * n_show))
    for i in range(n_show):
        s = i * stride
        y = n_show - i
        ax.barh(y, context, left=s, color=REAL_C, alpha=0.8, height=0.6)
        ax.barh(y, horizon, left=s + context, color=FAKE_C, alpha=0.8, height=0.6)
        ax.text(s + context + horizon + 0.5, y, f"surprise(t={s + context})", va="center", fontsize=8.5)
    ax.set_xlim(0, n_frames + 8)
    ax.set_yticks([])
    ax.set_xlabel("frame")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=REAL_C), plt.Rectangle((0, 0), 1, 1, color=FAKE_C)],
              labels=[f"context: {context} frames the model sees", f"target: next {horizon} frames it must predict"],
              loc="upper right", fontsize=8.5, frameon=False, bbox_to_anchor=(1, 1.35), ncol=2)
    ax.set_title(f"Sliding windows, stride {stride} frames", fontsize=10, loc="left")
    return ax


# ---------------------------------------------------------------- flow
def flow_to_rgb(flow2d: np.ndarray, max_mag: float | None = None) -> np.ndarray:
    """Middlebury colour wheel: hue = direction, saturation = speed."""
    import cv2
    u, v = flow2d[..., 0], flow2d[..., 1]
    mag, ang = cv2.cartToPolar(u.astype(np.float32), v.astype(np.float32))
    max_mag = max_mag or np.percentile(mag, 99) + 1e-6
    hsv = np.zeros((*u.shape, 3), np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = np.clip(mag / max_mag * 255, 0, 255).astype(np.uint8)
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def color_wheel(ax=None, size: int = 101):
    yy, xx = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    f = np.stack([xx, yy], -1)
    img = flow_to_rgb(f, max_mag=1.0)
    img[np.hypot(xx, yy) > 1] = 255
    ax = ax or plt.gca()
    ax.imshow(img)
    ax.set_title("flow colour key\n(hue = direction)", fontsize=8)
    ax.axis("off")
    return ax


def quiver(ax, flow2d: np.ndarray, step: int = 12, color="k", scale=None):
    h, w = flow2d.shape[:2]
    yy, xx = np.mgrid[step // 2:h:step, step // 2:w:step]
    ax.quiver(xx, yy, flow2d[yy, xx, 0], flow2d[yy, xx, 1], angles="xy", scale_units="xy",
              scale=scale, color=color, width=0.003)


def show_field(flow2d, title="", ax=None, step=8, background=None):
    ax = ax or plt.gca()
    if background is not None:
        ax.imshow(background, cmap="gray")
    else:
        ax.imshow(flow_to_rgb(flow2d))
    quiver(ax, flow2d, step=step)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return ax


def show_scalar(field, title="", ax=None, cmap="RdBu_r", sym=True):
    ax = ax or plt.gca()
    v = np.nanpercentile(np.abs(field), 99) if sym else None
    im = ax.imshow(field, cmap=cmap, vmin=-v if sym else None, vmax=v if sym else None)
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return ax


# ---------------------------------------------------------------- distributions
def real_vs_fake(df, feature: str, ax=None, label="label"):
    """Strip + box plot of one feature, real vs fake."""
    ax = ax or plt.gca()
    rng = np.random.default_rng(0)
    for i, (lab, c) in enumerate([("real", REAL_C), ("fake", FAKE_C)]):
        x = df.loc[df[label] == lab, feature].dropna().to_numpy()
        if not len(x):
            continue
        ax.boxplot([x], positions=[i], widths=0.5, showfliers=False,
                   medianprops=dict(color="k"), boxprops=dict(color=c))
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(x)), x, s=10, color=c, alpha=0.6)
    ax.set_xticks([0, 1], ["real", "fake"])
    ax.set_title(feature, fontsize=9)
    return ax


def forest(table, ax=None, col="cohens_d", lo="d_lo", hi="d_hi", xlabel="Cohen's d (fake - real)"):
    """Effect sizes with CIs, one row per feature."""
    t = table.iloc[::-1]
    ax = ax or plt.gca()
    y = np.arange(len(t))
    ax.errorbar(t[col], y, xerr=[t[col] - t[lo], t[hi] - t[col]], fmt="o", color="k", ecolor="#a0aec0", capsize=2)
    ax.axvline(0 if col != "auc" else 0.5, color="#e53e3e", lw=1, ls="--")
    ax.set_yticks(y, t.feature)
    ax.set_xlabel(xlabel)
    return ax


# ---------------------------------------------------------------- video
def write_video(frames: np.ndarray, path: str | Path, fps: float = 16) -> Path:
    """uint8 (T,H,W,3) -> MP4 (H.264) or GIF depending on extension."""
    import imageio.v3 as iio
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gif":
        iio.imwrite(path, frames, duration=1000 / fps, loop=0)
    else:
        h, w = frames.shape[1:3]
        frames = frames[:, : h - h % 2, : w - w % 2]
        iio.imwrite(path, frames, fps=fps, codec="libx264", macro_block_size=1)
    return path


def overlay_heat(frames: np.ndarray, heat: np.ndarray, alpha: float = 0.45, cmap: str = "inferno",
                 vmax: float | None = None, label: str = "model prediction error (not manipulation location)"):
    """Blend a (T,h,w) heat sequence over (T,H,W,3) frames. Heat is upsampled to frame size."""
    import cv2
    cm = plt.get_cmap(cmap)
    vmax = vmax or np.percentile(heat, 99)
    vmin = np.percentile(heat, 1)
    out = []
    for f, h in zip(frames, heat):
        hh = cv2.resize(h.astype(np.float32), (f.shape[1], f.shape[0]), interpolation=cv2.INTER_CUBIC)
        c = (cm(np.clip((hh - vmin) / (vmax - vmin + 1e-8), 0, 1))[..., :3] * 255).astype(np.uint8)
        o = (f * (1 - alpha) + c * alpha).astype(np.uint8)
        cv2.putText(o, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(o)
    return np.stack(out)


def frame_strip(frames: np.ndarray, n: int = 6, ax=None, title: str = ""):
    """n evenly spaced frames side by side."""
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    strip = np.concatenate([frames[i] for i in idx], axis=1)
    ax = ax or plt.gca()
    ax.imshow(strip, cmap="gray" if strip.ndim == 2 else None)
    ax.set_xticks([(i + 0.5) * frames.shape[2] for i in range(n)], [f"t={i}" for i in idx], fontsize=8)
    ax.set_yticks([])
    ax.set_title(title, fontsize=10, loc="left")
    return ax


# ---------------------------------------------------------------- animated GIFs (play on GitHub)
def gif(frames: np.ndarray, path: str | Path, fps: float = 8, width: int = 320, max_frames: int = 48):
    """Write frames as a small looping GIF and return an HTML object that embeds it.

    GitHub's notebook viewer ignores image/gif outputs (it shows the text fallback), and in a private
    repo it cannot fetch linked files either. An HTML <img> with the GIF inlined as a data: URI does
    play there (tested on 2026-11-21, docs/gif_test history). So every clip shown in a notebook goes
    through here.
    """
    import base64
    import cv2
    from IPython.display import HTML
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fr = frames[: max_frames] if len(frames) > max_frames else frames
    if fr.ndim == 3:
        fr = np.repeat(fr[..., None], 3, -1)
    h, w = fr.shape[1:3]
    if w > width:
        nh = int(round(h * width / w)) // 2 * 2
        fr = np.stack([cv2.resize(f, (width, nh), interpolation=cv2.INTER_AREA) for f in fr])
    from PIL import Image as PImage
    imgs = [PImage.fromarray(f).quantize(colors=128, method=PImage.Quantize.MEDIANCUT) for f in fr]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)
    b64 = base64.b64encode(path.read_bytes()).decode()
    return HTML(f'<img src="data:image/gif;base64,{b64}" alt="{path.stem}">')


def gif_from_video(src: str | Path, path: str | Path | None = None, fps: float | None = None, width: int = 320,
                   max_frames: int = 48):
    """GIF preview of an MP4 file (same name, .gif, unless `path` is given)."""
    from .data import load_video, probe
    src = Path(src)
    fps = fps or probe(src)["fps"]
    return gif(load_video(src, max_frames=max_frames), path or src.with_suffix(".gif"), fps=fps, width=width,
               max_frames=max_frames)


def side_by_side(clips: list[np.ndarray], labels: list[str], height: int = 200) -> np.ndarray:
    """Tile clips horizontally at a common height and length, with a label burnt into each."""
    import cv2
    n = min(len(c) for c in clips)
    out = []
    for c, lab in zip(clips, labels):
        h, w = c.shape[1:3]
        nw = int(round(w * height / h)) // 2 * 2
        r = np.stack([cv2.resize(f, (nw, height), interpolation=cv2.INTER_AREA) for f in c[:n]])
        for f in r:
            cv2.rectangle(f, (0, 0), (nw, 18), (0, 0, 0), -1)
            cv2.putText(f, lab[:48], (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(r)
    return np.concatenate(out, axis=2)
