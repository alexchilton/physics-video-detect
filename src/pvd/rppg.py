"""Remote photoplethysmography (rPPG) helpers for dfdc notebook 05 ("does a deepfake have a pulse?").

Skin gets slightly redder/darker with each heartbeat (more blood absorbs more green light). Averaged over
a face patch, the colour trace carries the pulse at a fraction of a grey level. POS (Wang et al. 2017,
"Algorithmic principles of remote PPG") projects the normalised RGB trace onto a plane orthogonal to the
skin tone, which cancels most of the brightness changes from motion and lighting, and keeps the pulse.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HR_BAND = (0.7, 4.0)          # Hz: 42 to 240 beats per minute


def traces(path: str | Path, n_frames: int = 300) -> dict | None:
    """Per-frame mean RGB of (a) the face's inner skin region, (b) a background patch of the same size
    in the top corner farthest from the face. Faces from YuNet on every frame; frames without a face
    are filled by the previous box. Returns fps, the two (T, 3) traces and the face size in pixels."""
    import cv2
    from . import dfdc as D
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    face_rgb, bg_rgb, box, sizes = [], [], None, []
    while len(face_rgb) < n_frames:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        faces = D.detect(f)
        if len(faces):
            box = faces[0][:4].astype(int)
        if box is None:
            continue
        x, y, w, h = box
        H, W = f.shape[:2]
        # inner skin region: middle 50% of the width, from 20% to 75% of the height (cheeks, nose, lower forehead)
        roi = f[max(y + int(0.20 * h), 0):min(y + int(0.75 * h), H), max(x + int(0.25 * w), 0):min(x + int(0.75 * w), W)]
        bx = 0 if x + w / 2 > W / 2 else W - w            # background: top corner on the other side from the face
        bg = f[0:min(h, H), max(bx, 0):max(bx, 0) + w]
        if roi.size == 0 or bg.size == 0:
            continue
        face_rgb.append(roi.reshape(-1, 3).mean(0)); bg_rgb.append(bg.reshape(-1, 3).mean(0)); sizes.append(w)
    cap.release()
    if len(face_rgb) < 3 * fps:
        return None
    return {"fps": float(fps), "face": np.array(face_rgb), "bg": np.array(bg_rgb), "face_px": float(np.median(sizes))}


def pos(rgb: np.ndarray, fps: float, win_s: float = 1.6) -> np.ndarray:
    """POS pulse signal from a (T, 3) RGB trace (Wang et al. 2017, algorithm 1, overlap-add)."""
    T = len(rgb)
    L = int(round(win_s * fps))
    h = np.zeros(T)
    P = np.array([[0, 1, -1], [-2, 1, 1]], float)
    for t in range(0, T - L + 1):
        c = rgb[t:t + L].T                                   # (3, L)
        cn = c / (c.mean(1, keepdims=True) + 1e-9)
        s = P @ cn
        hh = s[0] + (s[0].std() / (s[1].std() + 1e-9)) * s[1]
        h[t:t + L] += hh - hh.mean()
    return h


def bandpass(x: np.ndarray, fps: float, band=HR_BAND, order: int = 3) -> np.ndarray:
    from scipy.signal import butter, filtfilt
    b, a = butter(order, [band[0] / (fps / 2), band[1] / (fps / 2)], btype="band")
    return filtfilt(b, a, x)


def spectrum(x: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    from scipy.signal import welch
    f, p = welch(x, fs=fps, nperseg=min(len(x), int(8 * fps)), nfft=4096)
    return f, p


def heart_rate(x: np.ndarray, fps: float) -> dict:
    """Heart rate (bpm) at the spectral peak in 42-240 bpm, and its SNR in dB (de Haan & Jeanne 2013):
    power within +-6 bpm of the peak and of its first harmonic, against all other power in the band."""
    f, p = spectrum(bandpass(x, fps), fps)
    band = (f >= HR_BAND[0]) & (f <= HR_BAND[1])
    f0 = f[band][np.argmax(p[band])]
    sig = band & ((np.abs(f - f0) <= 0.1) | (np.abs(f - 2 * f0) <= 0.1))
    noise = band & ~sig
    return {"hr_bpm": float(60 * f0), "snr_db": float(10 * np.log10(p[sig].sum() / (p[noise].sum() + 1e-12)))}


def inject_and_encode(path: str | Path, out: str | Path, amp: float, crf: int, n_frames: int = 300,
                      bpm: float = 72.0) -> None:
    """Write a known pulse into the face pixels of a real video and re-encode it with H.264 at `crf`
    (0 = lossless). The pulse darkens green by `amp` grey levels and red by 0.4 * amp, in phase, at
    `bpm`, inside the face box of each frame: a positive control with a known answer."""
    import subprocess
    import cv2
    from . import dfdc as D
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
                            "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt",
                            "yuv444p" if crf == 0 else "yuv420p", str(out)], stdin=subprocess.PIPE)
    box, i = None, 0
    while i < n_frames:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32)
        faces = D.detect(f.astype(np.uint8))
        if len(faces):
            box = faces[0][:4].astype(int)
        if box is not None:
            x, y, w, h = box
            s = np.sin(2 * np.pi * bpm / 60 * i / fps)
            reg = f[max(y, 0):y + h, max(x, 0):x + w]
            reg[..., 1] -= amp * s
            reg[..., 0] -= 0.4 * amp * s
        # dither before rounding to 8 bit, so a sub-grey-level pulse survives quantisation on average
        f = np.clip(f + np.random.default_rng(i).uniform(-0.5, 0.5, f.shape), 0, 255).round().astype(np.uint8)
        enc.stdin.write(f.tobytes()); i += 1
    cap.release(); enc.stdin.close(); enc.wait()
