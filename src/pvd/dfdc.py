"""Kaggle Deepfake Detection Challenge (DFDC) helpers for the tutorial in dfdc/.

Data: the competition's train_sample_videos (400 labelled 10 s clips, 1080p, 30 fps) in
data/dfdc/x/train_sample_videos, with metadata.json (label, and for fakes the ORIGINAL video the
face was swapped into).

Face detection uses OpenCV's YuNet (a 230 kB ONNX model, no extra Python package). The winners used
MTCNN, RetinaFace or DSFD; YuNet gives the same output we need: a box and 5 landmarks
(right eye, left eye, nose tip, right and left mouth corner).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

ROOT = C.DATA / "dfdc"
VIDEOS = ROOT / "x" / "train_sample_videos"
CROPS = ROOT / "crops"
YUNET = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
LANDMARKS = ["right_eye", "left_eye", "nose", "mouth_right", "mouth_left"]


# ----------------------------------------------------------------- metadata
def load_meta() -> pd.DataFrame:
    """One row per video: name, label (1 = fake), original, group.

    group = the original video's name for a fake, the video's own name for a real clip.
    A fake and its original share a group, so a grouped split never puts the same scene and
    actor on both sides (this is the leak the winners guarded against).
    """
    m = json.loads((VIDEOS / "metadata.json").read_text())
    df = pd.DataFrame([{"name": k, "label": int(v["label"] == "FAKE"), "original": v.get("original")} for k, v in m.items()])
    df["group"] = np.where(df.label == 1, df.original, df.name)
    df["path"] = [str(VIDEOS / n) for n in df.name]
    df["original_in_sample"] = df.original.isin(set(df.name))
    return df.sort_values("name").reset_index(drop=True)


# ----------------------------------------------------------------- video
def read_frames(path: str | Path, n: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """n evenly spaced RGB frames (n, H, W, 3) and their indices. Decodes sequentially (seeking in
    these H.264 files is unreliable) and keeps only the wanted frames."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = np.linspace(0, max(total - 1, 0), n).astype(int)
    keep, frames, i = set(want.tolist()), [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i in keep:
            ok, f = cap.retrieve()
            if ok:
                frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1
        if i > want[-1]:
            break
    cap.release()
    return np.stack(frames), want[: len(frames)]


# ----------------------------------------------------------------- faces
_DET = None


def detector():
    global _DET
    if _DET is None:
        import cv2
        _DET = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), score_threshold=0.6, nms_threshold=0.3, top_k=50)
    return _DET


def detect(frame: np.ndarray) -> np.ndarray:
    """Faces in one RGB frame: (k, 15) = x, y, w, h, 5 landmarks (x, y), score; in frame pixels.

    Like the 1st-place solution, large frames are shrunk before detection (0.5x above 1000 px,
    0.33x above 1900 px) and the boxes scaled back.
    """
    import cv2
    h, w = frame.shape[:2]
    s = 0.33 if max(h, w) > 1900 else 0.5 if max(h, w) > 1000 else 1.0
    small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s != 1 else frame
    det = detector()
    det.setInputSize((small.shape[1], small.shape[0]))
    _, faces = det.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if faces is None:
        return np.zeros((0, 15), np.float32)
    faces = faces.copy()
    faces[:, :14] /= s
    return faces[np.argsort(-faces[:, 2] * faces[:, 3])]          # largest face first


def crop(frame: np.ndarray, face: np.ndarray, size: int = 380, margin: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Square crop around a face with `margin` of the face size added on each side (1st place: 30 %),
    isotropic resize to `size` with black padding. Returns the crop and the landmarks in crop pixels."""
    import cv2
    x, y, w, h = face[:4]
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))
    H, W = frame.shape[:2]
    pad = [max(0, -y0), max(0, y1 - H), max(0, -x0), max(0, x1 - W)]
    f = np.pad(frame, ((pad[0], pad[1]), (pad[2], pad[3]), (0, 0))) if any(pad) else frame
    c = f[y0 + pad[0]: y1 + pad[0], x0 + pad[2]: x1 + pad[2]]
    scale = size / c.shape[0]
    c = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    lm = face[4:14].reshape(5, 2).copy()
    lm[:, 0], lm[:, 1] = (lm[:, 0] - x0) * scale, (lm[:, 1] - y0) * scale
    return c, lm


def extract_video(path: str | Path, n_frames: int = 32, size: int = 380) -> dict:
    """Largest face of each of n_frames frames: crops (k, size, size, 3), landmarks (k, 5, 2), frame ids, scores."""
    frames, idx = read_frames(path, n_frames)
    crops, lms, ids, scores = [], [], [], []
    for f, i in zip(frames, idx):
        faces = detect(f)
        if len(faces):
            c, lm = crop(f, faces[0], size)
            crops.append(c); lms.append(lm); ids.append(i); scores.append(faces[0, 14])
    if not crops:
        return {"crops": np.zeros((0, size, size, 3), np.uint8), "landmarks": np.zeros((0, 5, 2)), "frames": np.zeros(0, int),
                "scores": np.zeros(0)}
    return {"crops": np.stack(crops), "landmarks": np.stack(lms), "frames": np.array(ids), "scores": np.array(scores)}


def cached_faces(name: str, path: str | Path | None = None, n_frames: int = 32, size: int = 380) -> dict:
    f = CROPS / f"{Path(name).stem}_{n_frames}_{size}.npz"
    if f.exists():
        return dict(np.load(f))
    d = extract_video(path or VIDEOS / name, n_frames, size)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **d)
    return d


# ----------------------------------------------------------------- augmentation (1st place)
def blackout_landmark(img: np.ndarray, lm: np.ndarray, part: str, rng=None) -> np.ndarray:
    """Black out the eyes, the nose or the mouth (1st-place "landmark dropout").

    The idea: a detector that can see the whole face learns the easiest artefact (often the eyes or
    mouth blending). Hiding one part at random forces it to find evidence everywhere.
    """
    import cv2
    out = img.copy()
    d = np.linalg.norm(lm[0] - lm[1])                               # eye distance sets the scale
    t = max(2, int(0.25 * d))
    if part == "eyes":
        cv2.line(out, tuple(lm[0].astype(int)), tuple(lm[1].astype(int)), (0, 0, 0), t * 2)
    elif part == "mouth":
        cv2.line(out, tuple(lm[3].astype(int)), tuple(lm[4].astype(int)), (0, 0, 0), t * 2)
    elif part == "nose":
        mid = ((lm[0] + lm[1]) / 2).astype(int)
        cv2.line(out, tuple(mid), tuple(lm[2].astype(int)), (0, 0, 0), t)
    return out


def random_blackout(img: np.ndarray, lm: np.ndarray, rng, p: float = 0.7) -> np.ndarray:
    """With probability p: eyes (0.5), else mouth (0.5), else nose (0.5), as in the 1st-place code."""
    if rng.random() >= p:
        return img
    for part in ["eyes", "mouth", "nose"]:
        if rng.random() < 0.5:
            return blackout_landmark(img, lm, part)
    return img


# ----------------------------------------------------------------- frame -> video aggregation
def agg_mean(p):
    return float(np.mean(p))


def agg_confident(p, t: float = 0.8):
    """1st place (Seferbekov), verbatim logic: if enough frames are confidently fake, average only those;
    if almost all are confidently real, average those; else the plain mean."""
    p = np.asarray(p)
    sz = len(p)
    fakes = np.count_nonzero(p > t)
    if fakes > sz // 2.5 and fakes > 11:
        return float(np.mean(p[p > t]))
    if np.count_nonzero(p < 0.2) > 0.9 * sz:
        return float(np.mean(p[p < 0.2]))
    return float(np.mean(p))


def agg_ntech(p):
    """3rd place (NtechLab): sharpen each score away from 0.5, clip to [0.01, 0.99], and weight by confidence."""
    p = np.asarray(p, float)
    d = p - 0.5
    ps = np.clip(0.5 + np.sign(d) * np.abs(d) ** 0.65, 0.01, 0.99)
    w = np.abs(d) + 1e-4
    return float((ps * w).sum() / w.sum())


def agg_rf(p):
    """4th place (RobustForensics) per-track rule: >70 % of frames above 0.85 -> their mean; >70 % below 0.15 -> their mean; else mean."""
    p = np.asarray(p, float)
    hi, lo = p > 0.85, p < 0.15
    if hi.mean() > 0.7:
        return float(p[hi].mean())
    if lo.mean() > 0.7:
        return float(p[lo].mean())
    return float(p.mean())


AGGREGATORS = {"mean": agg_mean, "median": lambda p: float(np.median(p)), "max": lambda p: float(np.max(p)),
               "1st: confident": agg_confident, "3rd: sharpen+weight": agg_ntech, "4th: thresholded mean": agg_rf}


def log_loss(y, p, eps: float = 1e-15) -> float:
    """The competition metric. Lower is better; a constant 0.5 scores ln 2 = 0.693."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ----------------------------------------------------------------- the 1st-place model
WINNER_URL = ("https://github.com/selimsef/dfdc_deepfake_challenge/releases/download/0.0.1/"
              "final_111_DeepFakeClassifier_tf_efficientnet_b7_ns_0_36")       # MIT licence, 1 of the 7 seeds
WINNER_FILE = ROOT / "models" / "final_111_b7"
WINNER_SEEDS = {"111": "final_111_DeepFakeClassifier_tf_efficientnet_b7_ns_0_36",      # the release holds 7 checkpoints (5 seeds);
                "555": "final_555_DeepFakeClassifier_tf_efficientnet_b7_ns_0_19"}      # the winning submission averaged all 7


def load_winner(device=None, seed: str = "111"):
    """Seferbekov's EfficientNet-B7 (seed 111 by default; 555 also listed), loaded WITHOUT running arbitrary pickle code.

    The checkpoint is an old-format pickle. Its opcodes reference only tensors, storages, an
    OrderedDict and one numpy float (the saved validation BCE), checked with pickletools on
    2026-11-21. So torch.load runs with weights_only=True and only those numpy types allow-listed.
    Architecture as in the winner's training/zoo/classifiers.py: encoder -> global average pool ->
    dropout -> Linear(2560, 1).
    """
    import re
    import timm
    import torch
    from numpy._core.multiarray import scalar
    url = WINNER_URL.rsplit("/", 1)[0] + "/" + WINNER_SEEDS[seed]
    path = WINNER_FILE if seed == "111" else ROOT / "models" / f"final_{seed}_b7"
    if not path.exists():
        import urllib.request
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    with torch.serialization.safe_globals([(scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = {re.sub(r"^module\.", "", k): v for k, v in ck["state_dict"].items()}

    class Winner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = timm.create_model("tf_efficientnet_b7.ns_jft_in1k", pretrained=False, num_classes=0)
            self.fc = torch.nn.Linear(2560, 1)

        def forward(self, x):
            return self.fc(self.encoder(x))           # timm's num_classes=0 model already pools and flattens

    m = Winner()
    m.encoder.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=False)
    m.fc.load_state_dict({"weight": sd["fc.weight"], "bias": sd["fc.bias"]})
    return m.eval().to(device or C.get_device())


def winner_predict(model, crops: np.ndarray, batch: int = 8) -> np.ndarray:
    """P(fake) for (k, 380, 380, 3) uint8 face crops, preprocessed as in the winner's kernel_utils.py."""
    import torch
    dev = next(model.parameters()).device
    mean, std = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.inference_mode():
        for i in range(0, len(crops), batch):
            x = torch.from_numpy(crops[i:i + batch]).permute(0, 3, 1, 2).float() / 255.0
            x = ((x - mean) / std).to(dev)
            out.append(torch.sigmoid(model(x)).float().cpu().numpy()[:, 0])
    return np.concatenate(out) if out else np.zeros(0)


# ----------------------------------------------------------------- FaceForensics++ and Celeb-DF (notebook 04)
FFPP = C.DATA / "ffpp"
FFPP_BENCH = C.DATA / "ffpp_benchmark" / "faceforensics_benchmark_images"
CELEBDF = C.DATA / "celebdf"
FFPP_METHODS = {"Deepfakes": "autoencoder face swap (the original 2017 'deepfakes' code)",
                "Face2Face": "expression transfer by 3D face model fitting and re-rendering (graphics, no learning)",
                "FaceSwap": "face swap by landmark fitting and blending (graphics, no learning)",
                "NeuralTextures": "expression transfer: a learned neural texture re-renders the mouth region",
                "FaceShifter": "face swap by a GAN with occlusion handling (2020, added to FF++ later)"}


def ffpp_rows(comp: str = "c23", n_targets: int | None = None) -> pd.DataFrame:
    """One row per FF++ video. A fake 'TTT_SSS' puts something of source video SSS onto target video
    TTT, so it shares background, body and camera with original TTT: group = target id."""
    odir = FFPP / "original_sequences" / "youtube" / comp / "videos"
    targets = sorted(p.stem for p in odir.glob("*.mp4"))
    targets = set(targets[:n_targets] if n_targets else targets)
    rows = [{"path": str(odir / f"{t}.mp4"), "method": "original", "label": 0, "target": t, "source": t, "comp": comp}
            for t in sorted(targets)]
    for m in FFPP_METHODS:
        mdir = FFPP / "manipulated_sequences" / m / comp / "videos"
        for p in sorted(mdir.glob("*.mp4")):
            t, s = p.stem.split("_")
            if t in targets:
                rows.append({"path": str(p), "method": m, "label": 1, "target": t, "source": s, "comp": comp})
    df = pd.DataFrame(rows)
    df["name"] = "ffpp_" + comp + "_" + df.method + "_" + df.path.map(lambda s: Path(s).stem)
    df["group"] = df.target
    return df


def celebdf_test_rows() -> pd.DataFrame:
    """Celeb-DF v2 official test list (517 videos). In the list file 1 = real; here label 1 = fake.
    group = the identity in the frame (Celeb-real/id0_0000 and Celeb-synthesis/id0_id16_0000 both
    show id0's video), so a fake and its real source stay in one bootstrap cluster."""
    rows = []
    for line in (CELEBDF / "List_of_testing_videos.txt").read_text().split("\n"):
        if not line.strip():
            continue
        lab, rel = line.split()
        folder, stem = rel.split("/")[0], Path(rel).stem
        rows.append({"path": str(CELEBDF / rel), "label": 1 - int(lab), "folder": folder,
                     "group": stem if folder == "YouTube-real" else stem.split("_")[0],
                     "name": "celebdf_" + folder + "_" + stem})
    return pd.DataFrame(rows)


def read_frames_at(path: str | Path, idx) -> np.ndarray:
    """RGB frames at exactly these indices (sequential decode). Used to compare a fake with its
    original frame by frame: both FF++ videos have the same frame numbering."""
    import cv2
    want, out = sorted(set(int(i) for i in idx)), {}
    cap = cv2.VideoCapture(str(path))
    i = 0
    while i <= want[-1]:
        if not cap.grab():
            break
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                out[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return np.stack([out[i] for i in want if i in out]) if out else np.zeros((0, 1, 1, 3), np.uint8)


def swap_difference(orig_path, fake_path, idx, size: int = 256) -> dict | None:
    """|fake - original| inside the original's face box, frame by frame, as a (size, size) mean map,
    plus the original's landmarks in crop pixels (to say WHERE on the face the change is)."""
    a, b = read_frames_at(orig_path, idx), read_frames_at(fake_path, idx)
    k = min(len(a), len(b))
    maps, lms = [], []
    for fa, fb in zip(a[:k], b[:k]):
        if fa.shape != fb.shape:
            continue
        faces = detect(fa)
        if not len(faces):
            continue
        ca, lm = crop(fa, faces[0], size)
        cb, _ = crop(fb, faces[0], size)
        maps.append(np.abs(ca.astype(np.float32) - cb.astype(np.float32)).mean(-1))
        lms.append(lm)
    if not maps:
        return None
    return {"map": np.mean(maps, 0), "landmarks": np.mean(lms, 0)}
