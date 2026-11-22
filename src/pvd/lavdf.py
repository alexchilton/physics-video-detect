"""LAV-DF helpers (Cai et al. 2022, "Do you really mean that? Content driven audio-visual deepfake dataset").

A LAV-DF fake takes a real VoxCeleb2 clip, replaces one to a few words of the transcript with words that flip
the meaning, synthesises the new words' audio (TTS in the speaker's voice), and/or re-renders the mouth
for them (lip-sync). `fake_periods` gives the replaced segments in seconds. Videos are 224x224 face crops
at 25 fps with 16 kHz mono audio.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

ROOT = C.DATA / "lavdf" / "LAV-DF"
FPS = 25.0
SR = 16000


def rows(split: str = "test") -> pd.DataFrame:
    """One row per video with its class: real, video-only, audio-only or both modified."""
    meta = json.loads((ROOT / "metadata.min.json").read_text())
    df = pd.DataFrame([m for m in meta if m["split"] == split])
    df["path"] = df.file.map(lambda f: str(ROOT / f))
    df["label"] = (df.n_fakes > 0).astype(int)
    df["kind"] = np.select([df.label == 0, df.modify_video & df.modify_audio, df.modify_video, df.modify_audio],
                           ["real", "both", "video-only", "audio-only"], "other")
    df["fake_s"] = df.fake_periods.map(lambda ps: float(sum(b - a for a, b in ps)))
    df["bytes_per_s"] = df.path.map(lambda p: Path(p).stat().st_size) / df.duration
    # group = the real clip a fake was made from (a real video is its own group)
    df["group"] = np.where(df.original.isna(), df.file, df.original)
    return df


def audio(path: str | Path) -> np.ndarray:
    """16 kHz mono float32 audio via ffmpeg."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def loudness(x: np.ndarray, n_frames: int) -> np.ndarray:
    """Log RMS per video frame (640 samples at 16 kHz / 25 fps), in dB."""
    hop = int(SR / FPS)
    x = x[: n_frames * hop]
    x = np.pad(x, (0, n_frames * hop - len(x)))
    return 20 * np.log10(np.sqrt((x.reshape(n_frames, hop) ** 2).mean(1)) + 1e-5)


def mouth_boxes(path: str | Path) -> np.ndarray:
    """(n_frames, 24, 32) grey mouth boxes, NaN where no face was found: the box `mouth` measures (YuNet's two mouth
    corners, centred, as wide as their distance, 0.9 x as tall). Only this box is ever shown in a notebook, never the face."""
    import cv2
    from . import dfdc as D
    cap = cv2.VideoCapture(str(path))
    boxes, lm = [], None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        faces = D.detect(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if len(faces):
            lm = faces[0][10:14]                     # mouth right x,y, mouth left x,y
        if lm is None:
            boxes.append(np.full((24, 32), np.nan, np.float32)); continue
        rx, ry, lx, ly = lm
        cx, cy, d = (rx + lx) / 2, (ry + ly) / 2, max(np.hypot(lx - rx, ly - ry), 8.0)
        src = np.float32([[cx - 0.5 * d, cy - 0.45 * d], [cx + 0.5 * d, cy - 0.45 * d], [cx - 0.5 * d, cy + 0.45 * d]])
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        boxes.append(cv2.warpAffine(g, cv2.getAffineTransform(src, np.float32([[0, 0], [32, 0], [0, 24]])), (32, 24)))
    cap.release()
    return np.array(boxes)


def mouth(path: str | Path) -> dict:
    """Per frame, from a 32 x 24 box placed on YuNet's two mouth corners (centred between them, as wide as
    their distance, 0.9 x as tall; every face sampled to the same size):
      open: share of pixels in the box's middle band darker than the clip's 15th percentile (the dark
            cavity of an open mouth);
      move: mean absolute change of the box from the previous frame.
    On 40 real test clips these followed loudness best of five variants tried (median best-lag correlation
    0.27 and 0.29 after 5-frame smoothing, vs 0.15-0.18 for mean darkness and vertical gradient)."""
    b = mouth_boxes(path)
    thr = np.nanpercentile(b, 15)
    open_ = (b[:, 8:16, 8:24] < thr).mean((1, 2)).astype(float)
    open_[np.isnan(b[:, 0, 0])] = np.nan
    move = np.r_[np.nan, np.abs(np.diff(b, axis=0)).mean((1, 2))]
    return {"open": open_, "move": move}


def smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    """Moving average over k frames; NaNs filled with the clip mean first."""
    from scipy.ndimage import uniform_filter1d
    x = np.asarray(x, float)
    return uniform_filter1d(np.where(np.isfinite(x), x, np.nanmean(x)), k)


def window_corr(a: np.ndarray, b: np.ndarray, lag: int = 1, w: int = 15) -> np.ndarray:
    """Correlation of a[t] with b[t + lag] in a window of w frames centred on each frame (NaN at the edges)."""
    T = len(a)
    bb = np.full(T, np.nan)
    if lag >= 0:
        bb[: T - lag] = b[lag:]
    else:
        bb[-lag:] = b[: T + lag]
    out = np.full(T, np.nan)
    h = w // 2
    for t in range(h, T - h):
        x, y = a[t - h:t + h + 1], bb[t - h:t + h + 1]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= w - 2 and x[ok].std() > 0 and y[ok].std() > 0:
            out[t] = np.corrcoef(x[ok], y[ok])[0, 1]
    return out


def zs(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-9)


def lag_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 8) -> np.ndarray:
    """Pearson correlation of a[t] with b[t + lag] for lag in -max_lag..max_lag (frames); NaNs dropped."""
    out = []
    for L in range(-max_lag, max_lag + 1):
        x, y = (a[: len(a) - L], b[L:]) if L >= 0 else (a[-L:], b[: len(b) + L])
        ok = np.isfinite(x) & np.isfinite(y)
        out.append(np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 10 else np.nan)
    return np.array(out)


def frame_mask(periods, n_frames: int) -> np.ndarray:
    """True for frames inside a fake period."""
    m = np.zeros(n_frames, bool)
    for a, b in periods:
        m[int(a * FPS):int(np.ceil(b * FPS))] = True
    return m
